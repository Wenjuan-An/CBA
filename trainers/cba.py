import os.path as osp

import json
import random
import math
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler

from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.metrics import compute_accuracy
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_optimizer, build_lr_scheduler

from clip import clip


def _sinkhorn_log_domain(cost, a, b, eps=0.05, n_iters=30):
    logK = -cost / eps
    log_a = torch.log(a.clamp_min(1e-8))
    log_b = torch.log(b.clamp_min(1e-8))
    log_u = torch.zeros_like(log_a)
    log_v = torch.zeros_like(log_b)
    for _ in range(n_iters):
        log_u = log_a - torch.logsumexp(logK + log_v.unsqueeze(1), dim=-1)
        log_v = log_b - torch.logsumexp(logK + log_u.unsqueeze(2), dim=-2)
    log_T = logK + log_u.unsqueeze(2) + log_v.unsqueeze(1)
    T = torch.exp(log_T)
    T = T / T.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    return T


def _normalized_entropy(p, dim=-1):
    """Normalized entropy in [0, 1]."""
    p = p.clamp_min(1e-8)
    return -(p * p.log()).sum(dim=dim) / math.log(p.shape[dim])


def _masked_softmax(logits, mask, dim=-1): 
 
    if mask is None:
        return torch.softmax(logits, dim=dim)
    mask = mask.to(dtype=torch.bool, device=logits.device)
    logits = logits.masked_fill(~mask, -1e4)
    prob = torch.softmax(logits, dim=dim)
    prob = prob * mask.to(prob.dtype)
    denom = prob.sum(dim=dim, keepdim=True)
    prob = prob / denom.clamp_min(1e-8)
    prob = torch.where(denom > 0, prob, torch.zeros_like(prob))
    return prob


def _build_text_semantic_mask(tokenized_prompts, n_prompt):
    pad_mask = tokenized_prompts.ne(0)
    N, L = tokenized_prompts.shape
    sem_mask = pad_mask.clone()
    sem_mask[:, 0] = False
    if n_prompt > 0 and 1 + n_prompt <= L:
        sem_mask[:, 1:1+n_prompt] = False
    eot = tokenized_prompts.argmax(dim=-1)
    sem_mask[torch.arange(N, device=tokenized_prompts.device), eot] = False
    return sem_mask


def load_clip_to_cpu(cfg):
    backbone_name = cfg.MODEL.BACKBONE.NAME
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")
    
    model = clip.build_model(state_dict or model.state_dict())

    return model


class VisionEncoderZS(nn.Module):
    def __init__(self, cfg, clip_model):
        super().__init__()

        visual = clip_model.visual
        self.ln_pre = visual.ln_pre
        self.transformer = visual.transformer.resblocks
        self.ln_post = visual.ln_post
        self.proj = visual.proj
        self.dtype = clip_model.dtype
        self.conv1 = clip_model.visual.conv1
        self.class_embedding = clip_model.visual.class_embedding
        self.positional_embedding = clip_model.visual.positional_embedding

    def forward(self, x):
        x = self.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1)
        x = x.permute(0, 2, 1)

        x = torch.cat([self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1)
        x = x + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x).type(self.dtype)
        x = x.permute(1, 0, 2)

        x = self.transformer(x)
    
        x = x.permute(1, 0, 2)
        x = self.ln_post(x)  # [B, 1+P, width]
        global_feat = x[:, 0, :] @ self.proj
        local_feat = x[:, 1:, :] @ self.proj  # patch tokens only
        return global_feat, local_feat


class VisionEncoder(nn.Module):
    def __init__(self, cfg, clip_model):
        super().__init__()
        visual = clip_model.visual
        self.ln_pre = visual.ln_pre
        self.transformer = visual.transformer.resblocks
        self.ln_post = visual.ln_post
        self.proj = visual.proj
        self.dtype = clip_model.dtype
        self.n_vpro = cfg.TRAINER.CBA.N_VPRO # prompt length

    def forward(self, x, p_visual):
        x = self.ln_pre(x).type(self.dtype)
        x = x.permute(1, 0, 2)

        for layer_idx, layer in enumerate(self.transformer):
            if layer_idx > 0:
                
                x[-self.n_vpro:] = p_visual[layer_idx-1].unsqueeze(1).expand(-1, x.shape[1], -1)
            x = layer(x)

        x = x.permute(1, 0, 2)  
        x = self.ln_post(x)
        global_feat = x[:, 0, :] @ self.proj

 
        n_prompt = self.n_vpro
        n_total = x.shape[1]
        n_patch = n_total - 1 - n_prompt
        local_tokens = x[:, 1:1+n_patch, :] @ self.proj  # [B, P, D]
        return global_feat, local_tokens


class VisionPromptLearner(nn.Module):
    def __init__(self, cfg, clip_model):
        super().__init__()
        self.n_vpro = cfg.TRAINER.CBA.N_VPRO
        self.pro_dim = clip_model.visual.ln_pre.weight.shape[0]
        self.dtype = clip_model.dtype
        self.conv1 = clip_model.visual.conv1
        self.class_embedding = clip_model.visual.class_embedding
        self.positional_embedding = clip_model.visual.positional_embedding
        self.layers = len(clip_model.visual.transformer.resblocks)
 
        self.p_visual = nn.ParameterList([nn.Parameter(torch.empty(self.n_vpro, self.pro_dim).type(self.dtype))
                                          for _ in range(self.layers-1)])
        for p in self.p_visual:
            nn.init.normal_(p, std=0.02)
 
        self.p_input = nn.Parameter(torch.empty(self.n_vpro, self.pro_dim))
        nn.init.normal_(self.p_input, std=0.02)

    def forward(self, x):
        x = x.type(self.dtype)
        x = self.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1)
        x = x.permute(0, 2, 1)
        x = torch.cat([self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], 
                                                                      dtype=x.dtype, device=x.device), x], dim=1) 
        x = x + self.positional_embedding.to(x.dtype)
        
 
        p_input = self.p_input.unsqueeze(0).expand(len(x), -1, -1)
        x = torch.cat([x, p_input], dim=1)

        return x, self.p_visual


class TextEncoderZS(nn.Module):
    def __init__(self, cfg, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer.resblocks
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype
        self.token_embedding = clip_model.token_embedding

    def forward(self, text, return_tokens=False):
        x = self.token_embedding(text).type(self.dtype)
        x = x + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)
        
        feats = []
        for _, layer in enumerate(self.transformer):
            x = layer(x)
            feats.append(x[text.argmax(dim=-1), torch.arange(x.shape[1])])


        x_full = x.permute(1, 0, 2)
        x = self.ln_final(x_full)
        eot = text.argmax(dim=-1)
  
        global_feat = x[torch.arange(x.shape[0]), eot] @ self.text_projection

        txt_feats = torch.stack(feats)

        if return_tokens:
            tok_ref = x_full @ self.text_projection  # [N,L,D]
            g_ref = F.normalize(global_feat.float(), dim=-1)
            tok_ref = F.normalize(tok_ref.float(), dim=-1)
            return g_ref, tok_ref
        
        return global_feat, txt_feats


class TextEncoder(nn.Module):
    def __init__(self, cfg, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer.resblocks
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype
        self.n_tpro = cfg.TRAINER.CBA.N_TPRO # prompt length
        self.n_set = cfg.TRAINER.CBA.N_SET # number of descriptions for each category

    def forward(self, x, p_ins, p_uni, tokenized_prompts, attn, flag, return_tokens=False):
 
        (l, c, d) = p_ins.shape
        p_ins = p_ins.reshape(l, c//self.n_set, self.n_set, d)  # (L, C, n_set, D)

        if not flag:
            p_ins = p_ins.unsqueeze(2).expand(-1, -1, self.n_set, -1, -1)
            p_ins = torch.flatten(p_ins, 1, 2)  # (L, C*n_set, n_set, D)

        p_ins = p_ins.permute(0, 2, 1, 3).type(self.dtype)
        x = (x + self.positional_embedding).type(self.dtype)
        x = x.permute(1, 0, 2)

        for layer_idx, layer in enumerate(self.transformer):
            if layer_idx > 0:
                prefix = x[:1]
                suffix = x[1+self.n_tpro+self.n_set:]

                ctx_g = p_uni[layer_idx - 1].unsqueeze(1).expand(self.n_tpro, prefix.shape[1], -1)
                ctx_h = p_ins[layer_idx - 1]
                x = torch.cat([prefix, ctx_g, ctx_h, suffix], dim=0)

            x = layer(x, attn[:, layer_idx])

        x = x.permute(1, 0, 2)  # [N,L,dim]
        x = self.ln_final(x)

        tok = x @ self.text_projection  # [N,L,D] in CLIP embedding space
        eot = tokenized_prompts.argmax(dim=-1)
        g = tok[torch.arange(tok.shape[0]), eot]  # [N,D]

        if not flag:
            g = g.reshape(g.shape[0]//self.n_set, self.n_set, -1)
        if return_tokens:
            sem_mask = _build_text_semantic_mask(tokenized_prompts, self.n_tpro + self.n_set)
            return g, tok, sem_mask
        return g


class PromptLearner(nn.Module):
    def __init__(self, cfg, classnames, info_topo, clip_model):
        super().__init__()
        self.n_tpro = cfg.TRAINER.CBA.N_TPRO # prompt length
        self.n_set = cfg.TRAINER.CBA.N_SET # number of descriptions for each category
        self.dtype = clip_model.dtype
        self.ctx_dim = clip_model.ln_final.weight.shape[0]
        self.layers = len(clip_model.transformer.resblocks)
        self.p_uni = nn.ParameterList([nn.Parameter(torch.empty(self.n_tpro, self.ctx_dim).type(self.dtype))
                                                      for _ in range(self.layers - 1)])
        for p in self.p_uni:
            nn.init.normal_(p, std=0.02)
            
        self.p_ins_projector = nn.Linear(self.ctx_dim, self.ctx_dim)
        self.p_input = nn.Parameter(torch.empty(self.n_tpro+self.n_set, self.ctx_dim))
        nn.init.normal_(self.p_input, std=0.02)
        
        self.classnames = [name.replace("_", " ") for name in classnames]
        self.info_topo = info_topo 
        self.n_cls = len(classnames)
        self.clip_model = clip_model
    def forward(self, feats, attns, flag):
        p_uni = self.p_uni
        prompts, attn = [], []
        prompt_prefix = " ".join(["X"] * (self.n_tpro+self.n_set))

        if flag:
            for name in self.classnames:
                id = random.randint(0, self.n_set-1)
                topo = self.info_topo[name][id]
                p = prompt_prefix + " " + name + ". " + ", ".join(topo['Entities']) + ". " + ", ".join(topo['Attributes']) + "."
 
                attn.append(attns[name][:, id])
                prompts.append(p)
        else:
            for name in self.classnames:
                # We leverage all structures from descriptions as a part of input respectively during evaluation.
                for id in range(self.n_set):
                    topo = self.info_topo[name][id]
                    p = prompt_prefix + " " + name + ". " + ", ".join(topo['Entities']) + ". "  + ", ".join(topo['Attributes']) + "." 
                    attn.append(attns[name][:, id])
                    prompts.append(p)
        
        attn = torch.stack(attn, dim=0)
            
        self.tokenized_prompts = torch.cat([clip.tokenize(p, truncate=True) for p in prompts]).cuda()  # (n_cls, n_tkn)
        with torch.no_grad():
            embedding = self.clip_model.token_embedding(self.tokenized_prompts).type(self.dtype)
        
        p_input = self.p_input.unsqueeze(0).expand(len(prompts), -1, -1)
        prefix = embedding[:, :1]
        suffix = embedding[:, 1+self.n_tpro+self.n_set:]
        
        # the input of the prompted text encoder
        p_ori = torch.cat([prefix, p_input, suffix], dim=1)

        # generate corresponding high-level prompt (p_ins)
        p_ins = []
        (l, c, n, d) = feats.shape
        feats = feats.reshape(l, c*n, d)
        for idx in range(self.layers - 1):
            feat = feats[idx].float()
            feat = feat + self.p_ins_projector(feat) 
            p_ins.append(feat)
        p_ins = torch.stack(p_ins, dim=0)

        return p_ori, p_ins, p_uni, attn


class TopoPromptLearner(nn.Module):
    def __init__(self, cfg, classnames, prompt_topo, clip_model):
        super().__init__()

        self.classnames = classnames
        self.dtype = clip_model.dtype
        self.n_set = cfg.TRAINER.CBA.N_SET # number of descriptions for each category
        self.n_tpro = cfg.TRAINER.CBA.N_TPRO # prompt length
        self.layers = len(clip_model.transformer.resblocks)
        
        # layer-wise scalar to weight indicating the strength of the relationship of entity-entity pairs and entity-attribute pairs
        self.e2e_scal = nn.Parameter(torch.zeros(self.layers, 1, 1, 1)) 
        self.e2a_scal = nn.Parameter(torch.zeros(self.layers, 1, 1, 1))
        
        self.attns_e2e = {classname: [] for classname in classnames}
        self.attns_e2a = {classname: [] for classname in classnames}

        prompt_prefix = " ".join(["X"] * (self.n_tpro + self.n_set))

        for classname in classnames:
            topos = prompt_topo[classname]
            for id in range(self.n_set):
                # generate text with classname, entities and attributes
                txt = self.generate_text(classname, prompt_prefix, topos[id])
                tokens = clip.tokenize(txt, truncate=True)[0]
                
                # generate pair-wise relationships
                e2e, e2a = self.extract_relationships(tokens, topos[id])

                # create attention matrix based on pair-wise relationships
                attn_e2e = self.create_attention_matrix(tokens, e2e)
                attn_e2a = self.create_attention_matrix(tokens, e2a)

                # save attention matrices
                self.attns_e2e[classname].append(attn_e2e)
                self.attns_e2a[classname].append(attn_e2a)

    # generate text with classname, entities and attributes
    def generate_text(self, classname, prompt_prefix, topo):
        entities = [w.lower() for w in topo['Entities']]
        attributes = [w.lower() for w in topo['Attributes']]
        txt = prompt_prefix + " " + classname + ". " + ", ".join(entities) + ". " + ", ".join(attributes) + "."
        return txt

    # generate pair-wise relationships from topological structure
    def extract_relationships(self, tokens, topo):
        entities = [w.lower() for w in topo['Entities']]
        attributes = [w.lower() for w in topo['Attributes']]
        e2e, e2a = [], []

        for w in topo['Entity-to-Entity Relationships']:
            if w['entity1'].lower() in entities and w['entity2'].lower() in entities:
                e1 = list(self.align(tokens, self.truncate(clip.tokenize(w['entity1']))[0]))
                e2 = list(self.align(tokens, self.truncate(clip.tokenize(w['entity2']))[0]))
                e2e.append([e1, e2])

        for w in topo['Entity-to-Attribute Relationships']:
            if w['entity'].lower() in entities and w['attribute'].lower() in attributes:
                e1 = list(self.align(tokens, self.truncate(clip.tokenize(w['entity']))[0]))
                e2 = list(self.align(tokens, self.truncate(clip.tokenize(w['attribute']))[0]))
                e2a.append([e1, e2])

        return e2e, e2a

    # create attention matrix based on pair-wise relationships
    def create_attention_matrix(self, tokens, relationships):
        n_tokens = len(tokens)
        attn = torch.zeros(n_tokens, n_tokens).cuda()

        for e in relationships:
            d11 = torch.tensor([[i] for i in e[0]]).type(torch.long)
            d21 = torch.tensor([e[1] for _ in range(len(e[0]))]).type(torch.long)
            d12 = torch.tensor([[i] for i in e[1]]).type(torch.long)
            d22 = torch.tensor([e[0] for _ in range(len(e[1]))]).type(torch.long)
            attn[d11, d21] += 1
            attn[d12, d22] += 1

        return attn

    # truncate token sequence according to EOS token
    def truncate(self, array):
        return array[:, 1:torch.argmax(array)]

    # find a sequence that matches the target token(s)
    def align(self, seq1, seq2):
        for idx in range(len(seq1) - len(seq2) + 1):
            if seq1[idx:idx + len(seq2)].equal(seq2):
                return range(idx, idx + len(seq2))
        return []

    def forward(self):
        attns = {}
        for classname in self.classnames:
            classname = classname.replace("_", " ")
            # weight generated matrices with two learnable scalars
            attns[classname] = self.e2e_scal * torch.stack(self.attns_e2e[classname]).cuda() + \
                               self.e2a_scal * torch.stack(self.attns_e2a[classname]).cuda()
        return attns


class OrthogonalResidualFusion(nn.Module):
    """Global orthogonal residual calibration."""

    def __init__(self, alpha0=0.2):
        super().__init__()
        alpha0 = min(max(float(alpha0), 1e-3), 1.0 - 1e-3)
        self.alpha_logit = nn.Parameter(
            torch.tensor(math.log(alpha0 / (1.0 - alpha0)), dtype=torch.float32)
        )

    def forward(self, g, g_zs):
        g = F.normalize(g.float(), dim=-1)
        g_zs = F.normalize(g_zs.float(), dim=-1)

        delta = g_zs - g.detach()
        delta = delta - (delta * g).sum(dim=-1, keepdim=True) * g

        alpha = torch.sigmoid(self.alpha_logit).clamp(0.0, 1.0)
        return F.normalize(g + alpha * delta, dim=-1)


class VisualTokenCalibrator(nn.Module):
    """OT reference matching, patch calibration, and relation preservation."""

    def __init__(
        self,
        eps=0.05,
        iters=30,
        rel_tau=0.07,
        detach_T=True,
        local_w_tau=1.0,
        init_scale=0.2,
    ):
        super().__init__()
        self.eps = float(eps)
        self.iters = int(iters)
        self.rel_tau = float(rel_tau)
        self.detach_T = bool(detach_T)
        self.local_w_tau = float(local_w_tau)

        s0 = min(max(float(init_scale), 1e-3), 1.0 - 1e-3)
        self.scale_logit = nn.Parameter(
            torch.tensor(math.log(s0 / (1.0 - s0)), dtype=torch.float32)
        )

    def forward(self, X_ref, X_cur):
        X_ref = F.normalize(X_ref.float(), dim=-1)
        X_cur = F.normalize(X_cur.float(), dim=-1)

        # OT matches frozen reference patches to task-adapted patches.
        batch_size, n_ref, _ = X_ref.shape
        n_cur = X_cur.shape[1]
        cost = 1.0 - torch.bmm(X_ref, X_cur.transpose(1, 2))
        cost = cost / cost.detach().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        ref_mass = X_ref.new_full((batch_size, n_ref), 1.0 / n_ref)
        cur_mass = X_cur.new_full((batch_size, n_cur), 1.0 / n_cur)
        T = _sinkhorn_log_domain(cost, ref_mass, cur_mass, self.eps, self.iters)
        loss_token = (T * cost).sum(dim=(-2, -1)).mean()

        mass = T.sum(dim=1)  # [B, Q]
        a = torch.softmax(mass / self.local_w_tau, dim=-1)
        proj = torch.bmm(T.transpose(1, 2), X_ref) / mass.unsqueeze(-1).clamp_min(1e-8)

        # Calibrate each patch by a gated orthogonal reference residual.
        scale = torch.sigmoid(self.scale_logit).clamp(0.0, 1.0)
        delta = proj - X_cur.detach()
        delta = delta - (delta * X_cur).sum(dim=-1, keepdim=True) * X_cur
        X_hat = F.normalize(X_cur + scale * delta, dim=-1)

        # Compare the transported reference relations with calibrated relations.
        R_ref = F.softmax(torch.bmm(X_ref, X_ref.transpose(1, 2)) / self.rel_tau, dim=-1)
        R_cal = F.softmax(torch.bmm(X_hat, X_hat.transpose(1, 2)) / self.rel_tau, dim=-1)
        T_rel = T.detach() if self.detach_T else T
        R_hat = torch.bmm(torch.bmm(T_rel.transpose(1, 2), R_ref), T_rel)
        R_hat = R_hat / R_hat.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        loss_rel = (R_hat - R_cal).square().mean()

        return X_hat, a, loss_token, loss_rel


class TextTokenCalibrator(nn.Module):
    """Calibrate text tokens using frozen CLIP text tokens as semantic references."""

    def __init__(self, sim_tau=0.07, init_scale=0.2):
        super().__init__()
        self.sim_tau = float(sim_tau)

        s0 = min(max(float(init_scale), 1e-3), 1.0 - 1e-3)
        scale_logit = torch.tensor(math.log(s0 / (1.0 - s0)), dtype=torch.float32)
        self.scale_logit = nn.Parameter(scale_logit)

    def forward(self, X_ref, X_cur, sem_mask):
        X_ref = F.normalize(X_ref.float(), dim=-1)
        X_cur = F.normalize(X_cur.float(), dim=-1)
        scale = torch.sigmoid(self.scale_logit).clamp(0.0, 1.0)

        sim = (X_cur * X_ref).sum(dim=-1)
        a = _masked_softmax(sim / self.sim_tau, sem_mask, dim=-1)

        delta = X_ref - X_cur.detach()
        delta = delta - (delta * X_cur).sum(dim=-1, keepdim=True) * X_cur
        X_hat = F.normalize(X_cur + scale * delta, dim=-1)

        loss_token = (1.0 - sim).masked_select(sem_mask).mean()
        return X_hat, a, loss_token


class CrossModalLocalAlignHead(nn.Module):
    """Local image-text matching with visual-token-weighted pooling and training-time OT alignment."""

    def __init__(self, vt_eps=0.05, vt_iters=30, pool_tau=0.07):
        super().__init__()
        self.vt_eps = float(vt_eps)
        self.vt_iters = int(vt_iters)
        self.pool_tau = float(pool_tau)

    def _ot_loss(self, Z_v, Z_t, a_v, a_t, t_mask=None):
        Z_v = F.normalize(Z_v.float(), dim=-1)
        Z_t = F.normalize(Z_t.float(), dim=-1)

        cost = 1.0 - torch.bmm(Z_v, Z_t.transpose(1, 2))
        a = a_v / a_v.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        b = a_t
        if t_mask is not None:
            b = b * t_mask.to(b.dtype)

        b_sum = b.sum(dim=-1, keepdim=True)
        b = torch.where(
            b_sum > 1e-8,
            b / b_sum.clamp_min(1e-8),
            a_t / a_t.sum(dim=-1, keepdim=True).clamp_min(1e-8),
        )

        T = _sinkhorn_log_domain(cost, a, b, eps=self.vt_eps, n_iters=self.vt_iters)
        mass_p = T.sum(dim=-1).clamp_min(1e-8)
        proj_t = torch.bmm(T, Z_t) / mass_p.unsqueeze(-1)

        loss_l2l = (a.unsqueeze(-1) * (1.0 - (Z_v * proj_t).sum(dim=-1, keepdim=True))).mean()
        sharp = (1.0 - _normalized_entropy(T.view(T.shape[0], -1), dim=-1)).clamp(0.0, 1.0)
        return loss_l2l, sharp

    def forward(
        self,
        *,
        img_tokens_hat,
        text_g,
        logit_scale,
        a_v,
        text_tokens_hat=None,
        a_t=None,
        text_mask=None,
        label=None,
        training=False,
    ):
        patch_logits = logit_scale * torch.einsum("bpd,nd->bpn", img_tokens_hat, text_g)
        tau = float(self.pool_tau)

        log_av = torch.log(a_v.clamp_min(1e-8)).unsqueeze(-1)
        logits_local = tau * torch.logsumexp(patch_logits / tau + log_av, dim=1)

        loss_vt_l2l = torch.tensor(0.0, device=img_tokens_hat.device, dtype=img_tokens_hat.dtype)
        sharp = torch.zeros(img_tokens_hat.shape[0], device=img_tokens_hat.device, dtype=img_tokens_hat.dtype)
        if training:
            gt_tok = text_tokens_hat[label]
            gt_a_t = a_t[label]
            gt_mask = text_mask[label] if text_mask is not None else None
            loss_vt_l2l, sharp = self._ot_loss(img_tokens_hat, gt_tok, a_v, gt_a_t, gt_mask)

        return logits_local, loss_vt_l2l, sharp


class CustomCLIP(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        for p in clip_model.parameters():
            p.requires_grad = False

        dname = "ImageNet" if "ImageNet" in cfg.DATASET.NAME else cfg.DATASET.NAME
        f_json = osp.join(cfg.DATASET.GPT_DIR + "/description", dname + ".json")
        f_topo = osp.join(cfg.DATASET.GPT_DIR + "/structure", dname + ".json")
        
        with open(f_json, 'r') as f:
            text_prompts = json.load(f)
        with open(f_topo, 'r') as f:
            text_topos = json.load(f)

        classnames = [name.replace("_", " ") for name in classnames]
        self.topo_prompt_learner = TopoPromptLearner(cfg, classnames, text_topos, clip_model)
        self.prompt_learner = PromptLearner(cfg, classnames, text_topos, clip_model)
        self.vision_prompt_learner = VisionPromptLearner(cfg, clip_model)
        self.image_encoder = VisionEncoder(cfg, clip_model)
        self.text_encoder = TextEncoder(cfg, clip_model)
        self.text_encoder_zs = TextEncoderZS(cfg, clip_model)
        self.image_encoder_zs = VisionEncoderZS(cfg, clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype
        cba_cfg = cfg.TRAINER.CBA

        img_alpha0 = float(getattr(cfg.TRAINER, "I_M", 0.2))
        txt_alpha0 = float(getattr(cfg.TRAINER, "T_M", 0.2))
        self.g_fuse_img = OrthogonalResidualFusion(alpha0=img_alpha0)
        self.g_fuse_txt = OrthogonalResidualFusion(alpha0=txt_alpha0)

        # This switch controls the auxiliary cross-modal OT loss for ablations.
        self.vt_on = bool(getattr(cba_cfg, "VT_ON", True))

        self.lam_vv_token = float(getattr(cba_cfg, "LAM_VV_TOKEN", 0.2))
        self.lam_vv_rel = float(getattr(cba_cfg, "LAM_VV_REL", 0.4))
        self.lam_tt_local = float(getattr(cba_cfg, "LAM_TT_LOCAL", 0.1))
        self.lam_vt_l2l = float(getattr(cba_cfg, "LAM_VT_L2L", 0.2))

        self.img_token_calib = VisualTokenCalibrator(
            eps=float(getattr(cba_cfg, "OT_EPS", 0.05)),
            iters=int(getattr(cba_cfg, "OT_ITERS", 30)),
            rel_tau=float(getattr(cba_cfg, "REL_TAU", 0.07)),
            detach_T=bool(getattr(cba_cfg, "DETACH_T", True)),
            local_w_tau=float(getattr(cba_cfg, "LOCAL_W_TAU", 1.0)),
            init_scale=float(getattr(cba_cfg, "VV_INIT_SCALE", 0.2)),
        )

        self.txt_token_calib = TextTokenCalibrator(
            sim_tau=float(getattr(cba_cfg, "TT_SIM_TAU", 0.07)),
            init_scale=float(getattr(cba_cfg, "TT_INIT_SCALE", 0.2)),
        )

        self.cm_local_head = CrossModalLocalAlignHead(
            vt_eps=float(getattr(cba_cfg, "VT_EPS", 0.05)),
            vt_iters=int(getattr(cba_cfg, "VT_ITERS", 30)),
            pool_tau=float(getattr(cba_cfg, "CM_POOL_TAU", 0.07)),
        )

        with torch.no_grad():
            zs_feats, zs_repres = [], []
            for classname in classnames:
                texts = text_prompts[classname]
                texts = clip.tokenize(texts).cuda()
                class_embeddings, features = self.text_encoder_zs(texts, return_tokens=False)
                class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
                class_embedding = class_embeddings.mean(dim=0)
                class_embedding /= class_embedding.norm()
                features /= features.norm(dim=-1, keepdim=True)
                zs_feats.append(features)
                zs_repres.append(class_embedding)
            self.text_features_zs = torch.stack(zs_repres, dim=1).cuda()
            self.text_features_ft = torch.stack(zs_feats, dim=1).cuda()
        self.w = cfg.TRAINER.W

    def forward(self, image, image2=None, label=None):
        logit_scale = self.logit_scale.exp()
        text_zs = F.normalize(self.text_features_zs.t().float(), dim=-1)
        if image2 is None:
            image2 = image

        image_features_zs, img_tokens_zs = self.image_encoder_zs(image2.type(self.dtype))
        image_features_zs = F.normalize(image_features_zs.float(), dim=-1)  # [B,D]
        img_tokens_zs = F.normalize(img_tokens_zs.float(), dim=-1)          # [B,P,D]

        attns = self.topo_prompt_learner()
        p_ori, p_ins, p_uni, attns = self.prompt_learner(self.text_features_ft, attns, self.training)
        tokenized_prompts = self.prompt_learner.tokenized_prompts

        text_features, text_tokens, text_sem_mask = self.text_encoder(
            p_ori, p_ins, p_uni, tokenized_prompts, attns, self.training, return_tokens=True
        )
 
        text_features = F.normalize(text_features.float(), dim=-1)
        text_tokens = F.normalize(text_tokens.float(), dim=-1)
        if not self.training:
            text_features = text_features.mean(dim=1)  # [N,D]

        x, p_visual = self.vision_prompt_learner(image)
        image_features, img_tokens = self.image_encoder(x, p_visual)
        image_features = F.normalize(image_features.float(), dim=-1)
        img_tokens = F.normalize(img_tokens.float(), dim=-1)

        image_g = self.g_fuse_img(image_features, image_features_zs)
        text_g = self.g_fuse_txt(text_features, text_zs)

        img_tokens_hat, a_v, loss_vv_token, loss_vv_rel = self.img_token_calib(img_tokens_zs, img_tokens)
 
        _, tok_ref = self.text_encoder_zs(tokenized_prompts, return_tokens=True)
        text_tokens_hat, a_t, loss_tt_local = self.txt_token_calib(tok_ref, text_tokens, text_sem_mask)

        logits_global = logit_scale * (image_g @ text_g.t())  # [B, N]
        local_ot_training = self.training and self.vt_on
        logits_local, loss_vt_l2l, sharp = self.cm_local_head(
            img_tokens_hat=img_tokens_hat,
            text_g=text_g,
            logit_scale=logit_scale,
            a_v=a_v,
            text_tokens_hat=text_tokens_hat,
            a_t=a_t,
            text_mask=text_sem_mask,
            label=label,
            training=local_ot_training,
        )

        gate_unc = _normalized_entropy(torch.softmax(logits_global.float(), dim=-1), dim=-1).unsqueeze(1)
        gate_ev = (1.0 - _normalized_entropy(a_v, dim=-1)).unsqueeze(1)
        gate_ot = sharp.unsqueeze(1)
        gate = torch.sigmoid(gate_unc + gate_ev + gate_ot)
        logits = logits_global + gate * logits_local

        if self.training:
            loss_global_image = 1.0 - F.cosine_similarity(
                image_g, image_features_zs, dim=-1, eps=1e-7
            ).mean()
            loss_global_text = 1.0 - F.cosine_similarity(
                text_g, text_zs, dim=-1, eps=1e-7
            ).mean()
            loss_all = F.cross_entropy(logits, label)
            loss = (
                loss_all
                + self.w * (loss_global_image + loss_global_text)
                + self.lam_vv_token * loss_vv_token
                + self.lam_vv_rel * loss_vv_rel
                + self.lam_tt_local * loss_tt_local
                + self.lam_vt_l2l * loss_vt_l2l
            )
            return logits, loss

        return logits


@TRAINER_REGISTRY.register()
class CBA(TrainerX):
    def check_cfg(self, cfg):
        assert cfg.TRAINER.CBA.PREC in ["fp16", "fp32", "amp"]

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames
        self.n_class = len(self.dm.dataset.classnames)

        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg).cuda()

        if cfg.TRAINER.CBA.PREC in ["fp32", "amp"]:
            # CLIP's default precision is fp16
            clip_model.float()

        print("Building custom CLIP")
        self.model = CustomCLIP(cfg, classnames, clip_model)

        print("Turning off gradients in both the image and the text encoder")

        train_keys = ("prompt_learner", "g_fuse", "img_token_calib", "txt_token_calib")
        for name, param in self.model.named_parameters():
            if not any(key in name for key in train_keys):
                param.requires_grad_(False)

        trainable_names = sorted(name for name, param in self.model.named_parameters() if param.requires_grad)
        print(f"Parameters to be updated: {trainable_names}")

        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model, cfg.MODEL.INIT_WEIGHTS)

        self.model.to(self.device)

        self.optim = build_optimizer(self.model, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("Model", self.model, self.optim, self.sched)

        self.scaler = GradScaler() if cfg.TRAINER.CBA.PREC == "amp" else None

    def forward_backward(self, batch):
        image1, image2, label = self.parse_batch_train(batch)

        logits, loss = self.model(image1, image2, label)

        self.model_backward_and_update(loss)

        loss_summary = {
            "loss": loss.item(),
            "acc": compute_accuracy(logits, label)[0].item(),
        }

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()

        return loss_summary

    def parse_batch_train(self, batch):
        images = batch["img"]
        image1, image2 = images[0], images[1]
        label = batch["label"]
        image1 = image1.to(self.device)
        image2 = image2.to(self.device)
        label = label.to(self.device)
        return image1, image2, label

    def load_model(self, directory, epoch=None):
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return

        names = self.get_model_names()

        # By default, the best model is loaded
        model_file = "model-best.pth.tar"

        if epoch is not None:
            model_file = "model.pth.tar-" + str(epoch)

        for name in names:
            model_path = osp.join(directory, name, model_file)

            if not osp.exists(model_path):
                raise FileNotFoundError('Model not found at "{}"'.format(model_path))

            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            epoch = checkpoint["epoch"]

            print("Loading weights to {} " 'from "{}" (epoch = {})'.format(name, model_path, epoch))
            # set strict=False
            self._models[name].load_state_dict(state_dict, strict=False)

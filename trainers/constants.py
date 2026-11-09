def get_dataset_specified_config(dataset):
    """Get dataset specific."""
    cfg = {
        "ImageNet": {
            "TRAINER.W":4.0,#9
            "DATALOADER.TRAIN_X.BATCH_SIZE": 4,
            "DATALOADER.TEST.BATCH_SIZE": 16,
            "OPTIM.MAX_EPOCH": 10,
        },
        "Caltech101": {
            "TRAINER.W": 6.0,  #8.0
            "INPUT.TRANSFORMS": ["randaugment", "normalize"],
        },
        "OxfordPets": {
            "TRAINER.W":3.0,   #7
        },
        "StanfordCars": {   
            "TRAINER.W": 6.0,#6
            "TRAINER.I_M": 0.2,
            "TRAINER.T_M": 0.2,
        },
        "OxfordFlowers": {
            "TRAINER.W": 7.0, #8
            "TRAINER.I_M": 0.9,
            "TRAINER.T_M": 0.9,
            "TRAINER.CBA.N_TPRO": 4,
        },
        "Food101": {
            "TRAINER.W": 5.0,#8
        },
        "FGVCAircraft": {
            "TRAINER.W": 5.0,#6
            "TRAINER.I_M": 0.5,
            "TRAINER.T_M": 0.5,
            "TRAINER.CBA.N_TPRO": 4,
            "INPUT.TRANSFORMS": ["random_resized_crop", "random_flip", "normalize"],
        },
        "SUN397": {
            "TRAINER.W": 7.0,#6
        },
        "DescribableTextures": {
            "TRAINER.W": 8.0,
            "TRAINER.I_M": 0.2,
            "TRAINER.T_M": 0.2,
            "INPUT.TRANSFORMS": ["randaugment", "normalize"],
        },
        "EuroSAT": {
            "TRAINER.W": 7.0,#7
            "TRAINER.I_M": 0.4,
            "TRAINER.T_M": 0.4,
            "TRAINER.CBA.N_TPRO": 4,
            "INPUT.TRANSFORMS": ["randaugment", "normalize"],
        },
        "UCF101": {
            "TRAINER.W": 9.0,#7
        },
    }.get(dataset, {})

    return [item for sublist in cfg.items() for item in sublist]

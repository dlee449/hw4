import os

import torch

import transformers
from transformers import T5ForConditionalGeneration, T5Config
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
import wandb

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

def setup_wandb(args):
    # Implement this if you wish to use wandb in your experiments
    wandb.init(project='hw4-text-to-sql', name=args.experiment_name, config=vars(args))

def freeze_layers(model, freeze_encoder_layers=0, freeze_decoder_layers=0):
    '''
    Freeze the first N layers of encoder and/or decoder.

    Args:
        model: T5ForConditionalGeneration model
        freeze_encoder_layers: Number of encoder layers to freeze (0-6 for T5-small)
        freeze_decoder_layers: Number of decoder layers to freeze (0-6 for T5-small)
    '''
    # Freeze encoder layers
    if freeze_encoder_layers > 0:
        for i in range(freeze_encoder_layers):
            for param in model.encoder.block[i].parameters():
                param.requires_grad = False
        print(f"Froze first {freeze_encoder_layers} encoder layers")

    # Freeze decoder layers
    if freeze_decoder_layers > 0:
        for i in range(freeze_decoder_layers):
            for param in model.decoder.block[i].parameters():
                param.requires_grad = False
        print(f"Froze first {freeze_decoder_layers} decoder layers")

    return model

def initialize_model(args):
    '''
    Helper function to initialize the model. You should be either finetuning
    the pretrained model associated with the 'google-t5/t5-small' checkpoint
    or training a T5 model initialized with the 'google-t5/t5-small' config
    from scratch.
    '''
    model_name = 'google-t5/t5-small'
    if args.finetune:
        model = T5ForConditionalGeneration.from_pretrained(model_name)
    else:
        config = T5Config.from_pretrained(model_name)
        model = T5ForConditionalGeneration(config)

    model.to(DEVICE)

    # Freeze layers if specified
    if hasattr(args, 'freeze_encoder_layers') and hasattr(args, 'freeze_decoder_layers'):
        if args.freeze_encoder_layers > 0 or args.freeze_decoder_layers > 0:
            model = freeze_layers(model, args.freeze_encoder_layers, args.freeze_decoder_layers)

    return model

def mkdir(dirpath):
    if not os.path.exists(dirpath):
        try:
            os.makedirs(dirpath)
        except FileExistsError:
            pass

def save_model(checkpoint_dir, model, best):
    # Save model checkpoint to be able to load the model later
    mkdir(checkpoint_dir)
    checkpoint_path = os.path.join(checkpoint_dir, 'best.pt' if best else 'last.pt')
    torch.save({'model_state_dict': model.state_dict()}, checkpoint_path)

def load_model_from_checkpoint(args, best, tokenizer=None):
    # Load model from a checkpoint
    checkpoint_dir = args.checkpoint_dir
    checkpoint_path = os.path.join(checkpoint_dir, 'best.pt' if best else 'last.pt')
    model = initialize_model(args)

    # Resize token embeddings to match the checkpoint if tokenizer is provided
    if tokenizer is not None:
        model.resize_token_embeddings(len(tokenizer))

    state_dict = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(state_dict['model_state_dict'])
    model.to(DEVICE)
    return model

def initialize_optimizer_and_scheduler(args, model, epoch_length):
    optimizer = initialize_optimizer(args, model)
    scheduler = initialize_scheduler(args, optimizer, epoch_length)
    return optimizer, scheduler

def initialize_optimizer(args, model):
    decay_parameters = get_parameter_names(model, transformers.pytorch_utils.ALL_LAYERNORM_LAYERS)
    decay_parameters = [name for name in decay_parameters if "bias" not in name]
    optimizer_grouped_parameters = [
        {
            "params": [
                p for n, p in model.named_parameters() if (n in decay_parameters and p.requires_grad)
            ],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters() if (n not in decay_parameters and p.requires_grad)
            ],
            "weight_decay": 0.0,
        },
    ]

    if args.optimizer_type == "AdamW":
        optimizer = torch.optim.AdamW(
            optimizer_grouped_parameters, lr=args.learning_rate, eps=1e-8, betas=(0.9, 0.999)
        )
    else:
        pass

    return optimizer
        
def initialize_scheduler(args, optimizer, epoch_length):
    num_training_steps = epoch_length * args.max_n_epochs
    num_warmup_steps = epoch_length * args.num_warmup_epochs

    if args.scheduler_type == "none":
        return None
    elif args.scheduler_type == "cosine":
        return transformers.get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)
    elif args.scheduler_type == "linear":
        return transformers.get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)
    else:
        raise NotImplementedError

def get_parameter_names(model, forbidden_layer_types):
    result = []
    for name, child in model.named_children():
        result += [
            f"{name}.{n}"
            for n in get_parameter_names(child, forbidden_layer_types)
            if not isinstance(child, tuple(forbidden_layer_types))
        ]
    # Add model specific parameters (defined with nn.Parameter) since they are not in any child.
    result += list(model._parameters.keys())
    return result

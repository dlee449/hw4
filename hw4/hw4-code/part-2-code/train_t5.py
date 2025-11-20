import os
import re
import argparse
from tqdm import tqdm

import torch
import torch.nn as nn
import numpy as np
import wandb

from t5_utils import initialize_model, initialize_optimizer_and_scheduler, save_model, load_model_from_checkpoint, setup_wandb
from transformers import GenerationConfig
from load_data import (
    load_t5_data,
    create_tokenizer,
    # ordinals_to_aliases,  # DISABLED: Not using ordinal conversion
    restore_table_declarations,
    natural_language_to_sql,
    decode_numbers,
    balance_parentheses,
    normalize_quotes,
    remove_unused_tables,
    collapse_repeating_underscores,
)
from utils import compute_metrics, save_queries_and_records

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
PAD_IDX = 0

def get_args():
    '''
    Arguments for training. You may choose to change or extend these as you see fit.
    '''
    parser = argparse.ArgumentParser(description='T5 training loop')

    # Model hyperparameters
    parser.add_argument('--finetune', action='store_true', help="Whether to finetune T5 or not")
    parser.add_argument('--freeze_encoder_layers', type=int, default=0, help="Number of encoder layers to freeze (0-6)")
    parser.add_argument('--freeze_decoder_layers', type=int, default=0, help="Number of decoder layers to freeze (0-6)")

    # Training hyperparameters
    parser.add_argument('--optimizer_type', type=str, default="AdamW", choices=["AdamW"])
    parser.add_argument('--learning_rate', type=float, default=5e-4)
    parser.add_argument('--weight_decay', type=float, default=0)
    parser.add_argument('--label_smoothing', type=float, default=0.0, help="Label smoothing value (0.0-1.0)")
    parser.add_argument('--scheduler_type', type=str, default="cosine", choices=["none", "cosine", "linear"])
    parser.add_argument('--num_warmup_epochs', type=int, default=1)
    parser.add_argument('--max_n_epochs', type=int, default=30)
    parser.add_argument('--patience_epochs', type=int, default=5)

    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--test_batch_size', type=int, default=16)

    # Generation hyperparameters
    parser.add_argument('--num_beams', type=int, default=5)
    parser.add_argument('--no_repeat_ngram_size', type=int, default=2)

    # Experiment
    parser.add_argument('--experiment_name', type=str, default='t5_experiment')
    parser.add_argument('--use_wandb', action='store_true')
    parser.add_argument('--no_pp', action='store_true', help="Disable prompt prefix")

    return parser.parse_args()

def train(args, model, train_loader, dev_loader, optimizer, scheduler, tokenizer):
    """Main training loop"""
    best_f1 = -1
    epochs_since_improvement = 0

    model_type = 'ft' if args.finetune else 'scr'
    checkpoint_dir = os.path.join('checkpoints', f'{model_type}_experiments', args.experiment_name)
    os.makedirs(checkpoint_dir, exist_ok=True)
    args.checkpoint_dir = checkpoint_dir
    gt_sql_path = 'data/dev.sql'
    gt_record_path = 'records/ground_truth_dev.pkl'
    model_sql_path = f'results/t5_{model_type}_{args.experiment_name}_dev.sql'
    model_record_path = f'records/t5_{model_type}_{args.experiment_name}_dev.pkl'
    for epoch in range(args.max_n_epochs):
        tr_loss = train_epoch(args, model, train_loader, optimizer, scheduler)
        print(f"Epoch {epoch}: Average train loss: {tr_loss:.4f}")

        # Evaluate
        eval_loss, record_f1, record_em, sql_em, error_rate = eval_epoch(
            args, model, dev_loader, gt_sql_path, model_sql_path,
            gt_record_path, model_record_path, tokenizer
        )

        print(f"Epoch {epoch}: Dev loss: {eval_loss:.4f}, Record F1: {record_f1:.4f}, Record EM: {record_em:.4f}, SQL EM: {sql_em:.4f}")
        print(f"Epoch {epoch}: {error_rate*100:.2f}% of generated outputs led to SQL errors")

        # WandB logging
        if args.use_wandb:
            wandb.log({
                'train/loss': tr_loss,
                'dev/loss': eval_loss,
                'dev/record_f1': record_f1,
                'dev/record_em': record_em,
                'dev/sql_em': sql_em,
                'dev/error_rate': error_rate,
            }, step=epoch)

        if record_f1 > best_f1:
            best_f1 = record_f1
            epochs_since_improvement = 0
            save_model(checkpoint_dir, model, best=True)
        else:
            epochs_since_improvement += 1

        save_model(checkpoint_dir, model, best=False)

        if epochs_since_improvement >= args.patience_epochs:
            print(f"Early stopping after {epoch+1} epochs (no improvement for {args.patience_epochs} epochs)")
            break

def train_epoch(args, model, train_loader, optimizer, scheduler):
    model.train()
    total_loss = 0
    total_tokens = 0
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    for encoder_input, encoder_mask, decoder_input, decoder_targets, _ in tqdm(train_loader):
        optimizer.zero_grad()

        encoder_input = encoder_input.to(DEVICE)
        encoder_mask = encoder_mask.to(DEVICE)
        decoder_input = decoder_input.to(DEVICE)
        decoder_targets = decoder_targets.to(DEVICE)

        logits = model(
            input_ids=encoder_input,
            attention_mask=encoder_mask,
            decoder_input_ids=decoder_input,
        )['logits']
        
        non_pad = decoder_targets != PAD_IDX
        loss = criterion(logits[non_pad], decoder_targets[non_pad])
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        with torch.no_grad():
            num_tokens = torch.sum(non_pad).item()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

    return total_loss / total_tokens

def eval_epoch(args, model, dev_loader, gt_sql_path, model_sql_path, gt_record_path, model_record_path, tokenizer):
    '''
    Evaluation loop used during training. Keeps track of model loss on SQL queries,
    the metrics compute_metrics returns, and the model's syntax error rate.

    Uses beam search generation to produce SQL queries and computes metrics.
    '''
    model.eval()

    criterion = nn.CrossEntropyLoss()
    total_loss = 0
    total_tokens = 0
    predictions = []

    with torch.no_grad():
        for encoder_input, encoder_mask, decoder_input, decoder_targets, _ in tqdm(dev_loader):
            encoder_input = encoder_input.to(DEVICE)
            encoder_mask = encoder_mask.to(DEVICE)
            decoder_input = decoder_input.to(DEVICE)
            decoder_targets = decoder_targets.to(DEVICE)

            # Compute loss
            outputs = model(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                decoder_input_ids=decoder_input,
            )
            logits = outputs.logits

            non_pad = decoder_targets != PAD_IDX
            loss = criterion(logits[non_pad], decoder_targets[non_pad])
            num_tokens = torch.sum(non_pad).item()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

            # Generate predictions
            generated = model.generate(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                max_length=600,
                num_beams=args.num_beams,
                no_repeat_ngram_size=7,  # Max aliases in training is 7, dev is 3
                early_stopping=True,
            )

            # Decode predictions
            batch_preds = tokenizer.batch_decode(generated, skip_special_tokens=True)

            # Post-process predictions
            processed_preds = []
            for pred in batch_preds:
                # Step 0: Lowercase everything (model should generate lowercase, but enforce it)
                pred = pred.lower()

                # Step 1: Fix "equal" operator stuck to other tokens
                # Handle cases like "city_nameequal", "equal'value'", etc.
                # Add space before "equal" if preceded by non-space (e.g., "nameequal" -> "name equal")
                pred = re.sub(r'(\S)(equal)\b', r'\1 \2', pred, flags=re.IGNORECASE)
                # Add space after "equal" if followed by non-space (e.g., "equal'value'" -> "equal 'value'")
                pred = re.sub(r'\b(equal)(\S)', r'\1 \2', pred, flags=re.IGNORECASE)

                # Step 2: Decode numeric placeholders (num-1-0-9 -> 109)
                pred = decode_numbers(pred)

                # Step 3: Restore underscores (ordinal conversion)
                # DISABLED: Not using ordinal conversion
                # This handles: "first_flight" -> "flight_1", "second_airport_service" -> "airport_service_2"
                # pred = ordinals_to_aliases(pred)

                # Remove repeated underscores that may appear after restoration
                pred = collapse_repeating_underscores(pred)

                # Step 4: Restore table declarations (FROM flight_1 -> FROM flight flight_1)
                pred = restore_table_declarations(pred)

                # Step 5: Remove unused tables from FROM clause (fix Cartesian product issue)
                pred = remove_unused_tables(pred)

                # Step 6: Convert natural language operators back to SQL and uppercase keywords/quotes
                pred = natural_language_to_sql(pred)

                # Step 7: Balance parentheses (fix unmatched parentheses)
                pred = balance_parentheses(pred)

                # Step 8: Cleanup - normalize quotes, remove spaces before/after periods, etc.
                pred = normalize_quotes(pred)

                # Remove spaces before and after periods (e.g., "flight_1 .from_airport" -> "flight_1.from_airport")
                pred = re.sub(r'\s+\.', '.', pred)  # Remove space before period
                pred = re.sub(r'\.\s+', '.', pred)  # Remove space after period

                # Remove spaces before opening parentheses to match ground truth format
                pred = re.sub(r' \(', '(', pred)

                # Add space before comma if not present to match ground truth format
                pred = re.sub(r'(?<! ),', ' ,', pred)

                # Normalize whitespace
                pred = ' '.join(pred.split())

                processed_preds.append(pred)

            predictions.extend(processed_preds)

    eval_loss = total_loss / total_tokens

    # Save predictions and compute metrics
    save_queries_and_records(predictions, model_sql_path, model_record_path)
    sql_em, record_em, record_f1, model_error_msgs = compute_metrics(
        gt_sql_path, model_sql_path, gt_record_path, model_record_path
    )
    error_rate = np.mean([1 if msg else 0 for msg in model_error_msgs])

    return eval_loss, record_f1, record_em, sql_em, error_rate



def test_inference(args, model, test_loader, model_sql_path, model_record_path, tokenizer):
    '''
    Inference to compute model's generated SQL queries and associated database records.
    Implementation is similar to eval_epoch but without ground truth comparisons.
    '''
    model.eval()
    predictions = []

    with torch.no_grad():
        for encoder_input, encoder_mask, _ in tqdm(test_loader):
            encoder_input = encoder_input.to(DEVICE)
            encoder_mask = encoder_mask.to(DEVICE)

            generated = model.generate(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                max_length=600,
                num_beams=args.num_beams,
                no_repeat_ngram_size=7,  # Max aliases in training is 7, dev is 3
                early_stopping=True,
            )

            batch_preds = tokenizer.batch_decode(generated, skip_special_tokens=True)

            # Post-process predictions
            processed_preds = []
            for pred in batch_preds:
                # Step 0: Lowercase everything (model should generate lowercase, but enforce it)
                pred = pred.lower()

                # Step 1: Fix "equal" operator stuck to other tokens
                # Handle cases like "city_nameequal", "equal'value'", etc.
                # Add space before "equal" if preceded by non-space (e.g., "nameequal" -> "name equal")
                pred = re.sub(r'(\S)(equal)\b', r'\1 \2', pred, flags=re.IGNORECASE)
                # Add space after "equal" if followed by non-space (e.g., "equal'value'" -> "equal 'value'")
                pred = re.sub(r'\b(equal)(\S)', r'\1 \2', pred, flags=re.IGNORECASE)

                # Step 2: Decode numeric placeholders (num-1-0-9 -> 109)
                pred = decode_numbers(pred)

                # Step 3: Restore underscores (ordinal conversion)
                # DISABLED: Not using ordinal conversion
                # This handles: "first_flight" -> "flight_1", "second_airport_service" -> "airport_service_2"
                # pred = ordinals_to_aliases(pred)

                # Step 3b: Collapse repeated underscores so identifiers stay canonical
                pred = collapse_repeating_underscores(pred)

                # Step 4: Restore table declarations (FROM flight_1 -> FROM flight flight_1)
                pred = restore_table_declarations(pred)

                # Step 5: Remove unused tables from FROM clause (fix Cartesian product issue)
                pred = remove_unused_tables(pred)

                # Step 6: Convert natural language operators back to SQL and uppercase keywords/quotes
                pred = natural_language_to_sql(pred)

                # Step 7: Balance parentheses (fix unmatched parentheses)
                pred = balance_parentheses(pred)

                # Step 8: Cleanup - normalize quotes, remove spaces before/after periods, etc.
                pred = normalize_quotes(pred)

                # Remove spaces before and after periods (e.g., "flight_1 .from_airport" -> "flight_1.from_airport")
                pred = re.sub(r'\s+\.', '.', pred)  # Remove space before period
                pred = re.sub(r'\.\s+', '.', pred)  # Remove space after period

                # Remove spaces before opening parentheses to match ground truth format
                pred = re.sub(r' \(', '(', pred)

                # Add space before comma if not present to match ground truth format
                pred = re.sub(r'(?<! ),', ' ,', pred)

                # Normalize whitespace
                pred = ' '.join(pred.split())

                processed_preds.append(pred)

            predictions.extend(processed_preds)

    save_queries_and_records(predictions, model_sql_path, model_record_path)

def main():
    # Get key arguments
    args = get_args()

    # Load the data and tokenizer
    train_loader, dev_loader, test_loader = load_t5_data(args.batch_size, args.test_batch_size, no_pp=args.no_pp)
    tokenizer = create_tokenizer()

    # Determine model type for file paths
    model_type = 'ft' if args.finetune else 'scr'
    experiment_name = args.experiment_name

    # Set checkpoint directory
    checkpoint_dir = os.path.join('checkpoints', f'{model_type}_experiments', experiment_name)
    args.checkpoint_dir = checkpoint_dir

    # Training mode
    if args.use_wandb:
        setup_wandb(args)

    model = initialize_model(args)
    model.resize_token_embeddings(len(tokenizer))

    optimizer, scheduler = initialize_optimizer_and_scheduler(args, model, len(train_loader))

    # Train
    print("\nStarting training...")
    train(args, model, train_loader, dev_loader, optimizer, scheduler, tokenizer)

    # Load best checkpoint after training
    model = load_model_from_checkpoint(args, best=True, tokenizer=tokenizer)
    model.eval()

    # Evaluate on dev set
    print("\n=== Evaluating on dev set ===")
    gt_sql_path = 'data/dev.sql'
    gt_record_path = 'records/ground_truth_dev.pkl'
    model_sql_path = f'results/t5_{model_type}_{experiment_name}_dev.sql'
    model_record_path = f'records/t5_{model_type}_{experiment_name}_dev.pkl'

    dev_loss, dev_record_em, dev_record_f1, dev_sql_em, dev_error_rate = eval_epoch(
        args, model, dev_loader, gt_sql_path, model_sql_path, gt_record_path, model_record_path, tokenizer
    )
    print(f"\nDev set results:")
    print(f"  Loss: {dev_loss:.4f}")
    print(f"  Record F1: {dev_record_f1:.4f}")
    print(f"  Record EM: {dev_record_em:.4f}")
    print(f"  SQL EM: {dev_sql_em:.4f}")
    print(f"  Error rate: {dev_error_rate*100:.2f}%")

    # Evaluate on test set
    print("\n=== Generating test set predictions ===")
    model_sql_path = f'results/t5_{model_type}_{experiment_name}_test.sql'
    model_record_path = f'records/t5_{model_type}_{experiment_name}_test.pkl'
    test_inference(args, model, test_loader, model_sql_path, model_record_path, tokenizer)
    print(f"\nTest predictions saved to:")
    print(f"  {model_sql_path}")
    print(f"  {model_record_path}")

if __name__ == "__main__":
    main()

import os
import utils
import pandas as pd
from torch.utils.data import DataLoader
import torch
from tqdm import tqdm

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
utils.hf_login("HF_TOKEN")

#### DEFINE PARAMS #####
BATCH_SIZE = 32

###### DEFINE MODELS #######
model_ids = [
    'google/gemma-2-9b-it',
    'meta-llama/Llama-3.1-8B-Instruct',
    'meta-llama/Llama-3.2-3B-Instruct',
    'mistralai/Mistral-7B-Instruct-v0.3',
    'microsoft/Phi-4-mini-instruct',
    'Qwen/Qwen3.5-9B',
    'google/gemma-4-E4B-it',
    'mistralai/Ministral-3-8B-Instruct-2512-BF16',
]

##### LOAD DATASETS #####
qnli_val = pd.read_csv('Datasets_clean/qnli_val_clean.csv')
qnli_val["label"] = qnli_val["label"].map({0: "entailment", 1: "not entailment"})

mnli_m_val = pd.read_csv('Datasets_clean/mnli_m_val_clean.csv')
mnli_m_val["label"] = mnli_m_val["label"].map({0: "entailment", 1: "neutral", 2: "contradiction"})

scitail_test = pd.read_csv('Datasets_clean/scitail_test_clean.csv')

#### COMBINE DATASETS AND EXAMPLE SETS ####
datasets = [
    ['qnli', qnli_val],
    ['mnli_m', mnli_m_val],
    ['scitail', scitail_test]
]

# LOOP OVER EACH MODEL FOR EVALUATION
for model_id in model_ids:

    # Skip models that are already done, before loading them
    is_model_finished = all(
        utils.is_finished(
            utils.create_checkpoint_path(params={'model_id': model_id, 'dataset_type': dataset_name,
                                                 'training_mode': 'zero_shot', 'seed_idx': None}),
            len(dataset))
        for dataset_name, dataset in datasets
    )
    if is_model_finished:
        print(f"{model_id}: already done, skipping")
        continue

    model, tokenizer = utils.load_model(model_id)

    # LOOP OVER DATASETS - EXAMPLE SETS
    for dataset_name, dataset in datasets:
                
        # Create Checkpoint Path
        checkpoint_params = {
            'model_id': model_id,
            'dataset_type': dataset_name,
            'training_mode': 'zero_shot',
            'seed_idx': None
        }
        checkpoint_path = utils.create_checkpoint_path(params=checkpoint_params)
        if utils.is_finished(checkpoint_path, len(dataset)):
            continue

        # Find the max_length for tokenization to avoid wasting computing.
        safe_max_length = utils.find_max_length(dataset, tokenizer=tokenizer, dataset_type=dataset_name,
                                                examples=None, kind='zero_shot')

        # Load checkpoint if it exists and continue with the questions that are left.
        # This way BATCH_SIZE can change between runs.
        predicted_labels, gold_labels, all_probs, all_log_scores, _ = utils.load_checkpoint(checkpoint_path=checkpoint_path)
        remaining_questions = dataset.iloc[len(predicted_labels):]
        labels = utils.get_labels(dataset_name)

        # Define dataset and create a dataloader.
        dataset_test = utils.MyDataset(dataframe=remaining_questions,
                                                examples=None,
                                                tokenizer=tokenizer,
                                                dataset_type=dataset_name,
                                                prompt_max_length=safe_max_length,
                                                label_max_length=3,
                                                kind='zero_shot')

        dataloader = DataLoader(dataset_test, batch_size=BATCH_SIZE, shuffle=False)

        # Loop over the batches
        with torch.no_grad():
            for i, batch in enumerate(tqdm(dataloader, desc="Evaluating", unit="batch")):

                input_ids_batch = batch["input_ids"].to(model.device) # Move to GPU
                attention_mask_batch = batch["attention_mask"].to(model.device) # Move to GPU
                gold_labels_batch = batch["labels"] # Keep to CPU

                batch_probs, batch_log_scores = utils.get_model_probs(batch_input_ids=input_ids_batch,
                                            batch_attention_mask=attention_mask_batch,
                                            dataset_type=dataset_name,
                                            model=model,
                                            tokenizer=tokenizer)

                batch_pred_indices = torch.argmax(batch_probs, dim=1)
                batch_pred_labels = [labels[i] for i in batch_pred_indices]

                predicted_labels.extend(batch_pred_labels)
                gold_labels.extend(gold_labels_batch)
                all_probs.extend(batch_probs.cpu().tolist())
                all_log_scores.extend(batch_log_scores.cpu().tolist())

                # Save checkpoint
                if i % 50 == 0 or i == len(dataloader) - 1:
                    torch.save({"predicted_labels": predicted_labels,
                                "gold_labels": gold_labels,
                                'all_probs': all_probs,
                                'all_log_scores': all_log_scores,
                                "batch_no": i+1}, checkpoint_path)

                    print(f"Checkpoint saved: {i+1}, {checkpoint_path}")

    # Free the GPU for the next model
    del model
    torch.cuda.empty_cache()

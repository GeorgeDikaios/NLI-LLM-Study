import os
import utils
import pandas as pd
import torch

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
utils.hf_login("HF_TOKEN")

#### DEFINE PARAMS #####
BATCH_SIZE = 32  # Lower it if the GPU runs out of memory
ONLY_ONE_SHOT = False  # Set to True to run only the one-shot setups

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

##### LOAD DEMONSTRATION EXAMPLES SETS #######
qnli_subsets_df = pd.read_csv('Example_subsets/qnli_few_shot_subsets.csv')
qnli_subsets_df["label"] = qnli_subsets_df["label"].map({0: "entailment", 1: "not entailment"})
qnli_examples = [group for _, group in qnli_subsets_df.groupby('seed_id')]

mnli_subsets_df = pd.read_csv('Example_subsets/mnli_few_shot_subsets.csv')
mnli_subsets_df["label"] = mnli_subsets_df["label"].map({0: "entailment", 1: "neutral", 2: "contradiction"})
mnli_examples = [group for _, group in mnli_subsets_df.groupby('seed_id')]

scitail_subsets_df = pd.read_csv('Example_subsets/scitail_few_shot_subsets.csv')
scitail_examples = [group for _, group in scitail_subsets_df.groupby('seed_id')]

##### LOAD DATASETS #####
qnli_val = pd.read_csv('Datasets_clean/qnli_val_clean.csv')
qnli_val["label"] = qnli_val["label"].map({0: "entailment", 1: "not entailment"})

mnli_m_val = pd.read_csv('Datasets_clean/mnli_m_val_clean.csv')
mnli_m_val["label"] = mnli_m_val["label"].map({0: "entailment", 1: "neutral", 2: "contradiction"})

scitail_test = pd.read_csv('Datasets_clean/scitail_test_clean.csv')

#### COMBINE DATASETS AND EXAMPLE SETS ####
dataset_examples = [
    ['qnli', qnli_val, qnli_examples],
    ['mnli_m', mnli_m_val, mnli_examples],
    ['scitail', scitail_test, scitail_examples]
]

# LOOP OVER EACH MODEL FOR EVALUATION
for model_id in model_ids:

    # Skip models that are already done, before loading them
    unfinished_setups = 0
    for dataset_name, dataset, example_sets in dataset_examples:
        labels = utils.get_labels(dataset_name)
        shot_names = [f"1shot_{label}" for label in labels]
        if not ONLY_ONE_SHOT:
            shot_names += [f"{size}shot" for size in sorted(set([len(labels), 3, 5, 8, 10, 15]))]
        for seed_idx in range(len(example_sets)):
            for shot_name in shot_names:
                checkpoint_path = utils.create_checkpoint_path(params={'model_id': model_id, 'dataset_type': dataset_name,
                                                                       'training_mode': shot_name, 'seed_idx': seed_idx})
                unfinished_setups += not utils.is_finished(checkpoint_path, len(dataset))
    if unfinished_setups == 0:
        print(f"{model_id}: already done, skipping")
        continue
    print(f"{model_id}: {unfinished_setups} setups to run")

    model, tokenizer = utils.load_model(model_id, dtype=torch.float16)

    # LOOP OVER DATASETS - EXAMPLE SETS
    for dataset_name, dataset, example_sets in dataset_examples:
        
        # LOOP OVER EXAMPLE SET
        for seed_idx, example_set in enumerate(example_sets):
            label_col = 'label'
            num_labels = dataset[label_col].nunique()
            sizes = sorted(set([num_labels, 3, 5, 8, 10, 15]))
            singles, nested = utils.build_nested_shots(example_set, label_col, sizes)

            all_shots = {
                **{f"1shot_{lab}": ids for lab, ids in singles.items()},
                **{f"{size}shot": ids for size, ids in nested.items()}
            }

            if ONLY_ONE_SHOT:
                all_shots = {shot_name: shot_examples for shot_name, shot_examples in all_shots.items() if shot_name.startswith("1shot")}

            # LOOP OVER NUMBER OF EXAMPLES
            for shot_name, shot_examples in all_shots.items():
                
                # Create Checkpoint Path
                checkpoint_params = {
                    'model_id': model_id,
                    'dataset_type': dataset_name,
                    'training_mode': shot_name,
                    "seed_idx": seed_idx
                }
                checkpoint_path = utils.create_checkpoint_path(params=checkpoint_params)
                if utils.is_finished(checkpoint_path, len(dataset)):
                    continue

                # Make examples for prompt
                sentence1, sentence2, _ = utils.get_sentence_fields(dataset_name)
                prompt_examples = ''
                for i, (_, row) in enumerate(shot_examples.iterrows()):
                    prompt_examples += f"Example {i+1}\n{sentence1}: {row[sentence1.lower()]}\n{sentence2}: {row[sentence2.lower()]}\nAnswer: {row['label']}\n\n"

                print(f"{model_id} {dataset_name} seed {seed_idx} {shot_name}")
                probs, log_scores = utils.score_with_shared_examples(dataset=dataset,
                                                                     examples=prompt_examples,
                                                                     dataset_type=dataset_name,
                                                                     model=model,
                                                                     tokenizer=tokenizer,
                                                                     batch_size=BATCH_SIZE)
                labels = utils.get_labels(dataset_name)

                # Each setup is saved once it is complete. After a crash only the current setup is lost.
                # Written to a temporary file first, so a crash while saving leaves no broken checkpoint.
                torch.save({"predicted_labels": [labels[label_number] for label_number in probs.argmax(dim=1)],
                            "gold_labels": dataset['label'].tolist(),
                            'all_probs': probs.tolist(),
                            'all_log_scores': log_scores.tolist()}, checkpoint_path + '.tmp')
                os.replace(checkpoint_path + '.tmp', checkpoint_path)

    # Free the GPU for the next model
    del model
    torch.cuda.empty_cache()

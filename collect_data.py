import os
import pandas as pd
import torch
import utils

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
datasets = ['mnli_m', 'qnli', 'scitail']
seed_idxs = range(10)

# Earlier results, if there are any. They are kept for every model that has no new checkpoints.
EXISTING_RESULTS = 'Results_combined.parquet'
NEW_RESULTS = 'Results_all_models.parquet'

setup_frames = []
missing_setups = []

for model_id in model_ids:
    for dataset in datasets:
        labels = utils.get_labels(dataset)
        sizes = sorted(set([len(labels), 3, 5, 8, 10, 15]))
        shot_names = [f'1shot_{label}' for label in labels] + [f'{size}shot' for size in sizes]
        setups = [('zero_shot', None)] + [(shot_name, seed_idx) for shot_name in shot_names for seed_idx in seed_idxs]

        for shot_name, seed_idx in setups:
            checkpoint_path = utils.create_checkpoint_path({'model_id': model_id, 'dataset_type': dataset,
                                                            'training_mode': shot_name, 'seed_idx': seed_idx})
            if not os.path.exists(checkpoint_path):
                missing_setups.append((model_id, dataset, shot_name, seed_idx))
                continue

            checkpoint = torch.load(checkpoint_path)
            # Checkpoints from before the attention mask fix have no 'all_log_scores'
            if 'all_log_scores' not in checkpoint:
                missing_setups.append((model_id, dataset, shot_name, seed_idx))
                continue

            shot_count, condition = (0, None) if shot_name == 'zero_shot' else utils.parse_shot_name(shot_name)
            setup_frame = pd.DataFrame({
                'model': model_id,
                'dataset': dataset,
                'shot_count': shot_count,
                'condition': condition,
                'seed_idx': seed_idx,
                'item_idx': range(len(checkpoint['predicted_labels'])),
                'gold_label': checkpoint['gold_labels'],
                'prediction': checkpoint['predicted_labels'],
            })
            setup_frame['correct'] = (setup_frame['gold_label'] == setup_frame['prediction']).astype(int)
            for label_number, label in enumerate(labels):
                setup_frame[f'prob_{label}'] = [row[label_number] for row in checkpoint['all_probs']]
                setup_frame[f'log_score_{label}'] = [row[label_number] for row in checkpoint['all_log_scores']]
            setup_frames.append(setup_frame)

df = pd.concat(setup_frames, ignore_index=True)
collected_models = df['model'].unique()

for model_id in model_ids:
    missing_count = sum(missing_setup[0] == model_id for missing_setup in missing_setups)
    if missing_count and model_id in collected_models:
        print(f'WARNING: {model_id} is not complete, {missing_count} setups have no checkpoint yet')
    elif missing_count:
        print(f'{model_id}: no new checkpoints')

if os.path.exists(EXISTING_RESULTS):
    existing_df = pd.read_parquet(EXISTING_RESULTS)
    df = pd.concat([existing_df[~existing_df['model'].isin(collected_models)], df], ignore_index=True)
df['seed_idx'] = df['seed_idx'].astype(float)

print(df.groupby(['model', 'dataset', 'shot_count']).size().unstack(fill_value=0))
df.to_parquet(NEW_RESULTS, index=False)

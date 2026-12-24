import copy
import matplotlib.pyplot as plt
import torch
import os
import numpy
import pandas
from typing import Any, Tuple, List
from huggingface_hub import login
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
from torch.utils.data import Dataset
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, matthews_corrcoef, cohen_kappa_score, ConfusionMatrixDisplay, recall_score, precision_score
from collections import defaultdict, deque
from tqdm import tqdm

def parse_shot_name(shot_name):
    if '_' in shot_name:
        shot_str, condition = shot_name.split('_', 1)
        shot_count = int(shot_str.replace('shot', ''))
    else:
        shot_count = int(shot_name.replace('shot', ''))
        condition = None
    return shot_count, condition

def get_sentence_fields(dataset_type):
    dataset_type = dataset_type.split('_')[0]
    
    # Format the prompt depending on dataset_type
    if dataset_type == "mnli":
        sentence1 = "premise"
        sentence2 = "hypothesis"
        labels = "'contradiction', 'neutral' or 'entailment'"
    elif dataset_type == "qnli":
        sentence1 = "Sentence"
        sentence2 = "Question"
        labels = "'not entailment' or 'entailment'"
    elif dataset_type == "scitail":
        sentence1 = "premise"
        sentence2 = "hypothesis"
        labels = "'neutral' or 'entails'"
    else:
        raise ValueError(f"Invalid type: {dataset_type}. Choose one of 'mnli', 'qnli' or 'scitail'.")
    return sentence1, sentence2, labels

def make_prompt(row, dataset_type, kind, examples=None):
    dataset_type = dataset_type.split('_')[0]

    sentence1, sentence2, labels = get_sentence_fields(dataset_type)

    if kind == 'zero_shot':
        user_content = (f"Does the {sentence1} entail the {sentence2}? Answer exactly one word: {labels}\n"
                        f"{sentence1}: {row[sentence1.lower()]}\n"
                        f"{sentence2}: {row[sentence2.lower()]}\n"
                        f"Answer:")
        message = [{"role": "user", "content": user_content}]
    elif kind == "few_shot":
        user_content = (f"Examples:\n{examples} \nGiven the above examples as reference does the {sentence1} entail the {sentence2} in the following case? "
                        f"Answer exactly one word in lowercase as in the examples: {labels}. \n{sentence1}: {row[sentence1.lower()]} \n{sentence2}: {row[sentence2.lower()]} \nAnswer:")
        message = [{"role": "user", "content": user_content}]
    else:
        raise ValueError(f"Unknown kind: {kind}")
    return message

def get_lengths(df: pandas.DataFrame, tokenizer: Any, dataset_type: str, examples: str = None, kind: str = 'zero_shot') -> Tuple[List[int], List[int]]:
    """
    Tokenizes the prompts and labels, returns lists of token lengths.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing sentence1, sentence2, and label.
    tokenizer : Any
        Tokenizer instance (from AutoTokenizer).
    dataset_type : str
        One of 'mnli', 'qnli', or 'scitail'.
    chat_template : bool
        Whether to use apply_chat_template or normal tokenization.
    examples : str
        Few-shot examples to include if kind='few_shot'.
    kind : str
        'zero_shot', 'few_shot', 'CoT', or 'MP'.

    Returns
    -------
    Tuple[List[int], List[int]]
        - prompt_token_lengths: List of token lengths for each prompt
        - label_token_lengths: List of token lengths for each label
    """
    # Build all prompts in a list
    prompt_token_lengths = []
    for _, row in df.iterrows():
        # Get the full message list directly from your standardized function
        messages = make_prompt(row, dataset_type, kind, examples)
        
        # Format the prompt using chat template (without tokenizing yet)
        formatted_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False  # ignored by models without a thinking mode
        )
        
        # Now tokenize the formatted prompt without padding
        encoded_output = tokenizer(
            formatted_prompt,
            add_special_tokens=False,
            padding=False,
            truncation=False
        )
        prompt_token_lengths.append(len(encoded_output["input_ids"]))

    labels = get_labels(dataset_type=dataset_type)
    # Tokenize labels without special tokens or padding
    label_token_lengths = []
    for label in labels:
        label_ids = tokenizer.encode(label, add_special_tokens=False)
        label_token_lengths.append(len(label_ids))

    return prompt_token_lengths, label_token_lengths


def find_max_length(df: Any, tokenizer: Any, dataset_type: str, examples: str = None,
                     kind: str = 'zero_shot', fraction: float = 0.002) -> None:
    """
    Plots a histogram of the prompt lengths and prints the max size.

    Parameters
    ----------
    df: pd.DataFrame
        A DataFrame containing sentence1, sentence2 and label
    tokenizer: PreTrainedTokenizerBase
        A tokenizer instance via AutoTokenizer.from_pretrained().
    type: str
        The type of dataset.
            - "mnli"
            - "qnli"
            - "scitail"

    Returns
    -------
    """
    prompt_lengths, label_lengths = get_lengths(df, tokenizer, dataset_type, examples, kind)
    
    plt.hist(prompt_lengths, bins=50)
    plt.show()
        
    print("Max prompt length:", max(prompt_lengths))
    print("Max label length:", max(label_lengths))
    safe_max_legth = compute_safe_max_length(df, tokenizer, dataset_type, examples=examples, kind=kind, fraction=fraction)
    return safe_max_legth

def compute_safe_max_length(df: Any, tokenizer: Any, dataset_type: str, examples: str = None,
                            kind: str = 'zero_shot', fraction: float = 0.002) -> int:
    """
    Computes a prompt max length that would truncate at most a given fraction of examples.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset containing sentence1, sentence2, and label.
    tokenizer : Any
        Tokenizer instance (from AutoTokenizer).
    dataset_type : str
        One of 'mnli', 'qnli', or 'scitail'.
    model_type : str
        The type of model ('llama', 'flan_t5', 'mistral', 'gemma', etc.).
    kind : str
        Prompt type: 'zero_shot', 'few_shot', 'CoT', or 'MP'.
    fraction : float
        Fraction of examples allowed to be truncated (default 0.002 = 0.2%).

    Returns
    -------
    max_length : int
        Suggested max token length for prompts.
    """
    # Get token lengths without truncation
    prompt_lengths, _ = get_lengths(df, tokenizer, dataset_type, examples=examples, kind=kind)

    lengths = numpy.array(prompt_lengths)
    # Compute the percentile corresponding to 1 - fraction
    max_length = int(numpy.percentile(lengths, 100 * (1 - fraction)))

    n_truncated = numpy.sum(lengths > max_length)
    percent_truncated = n_truncated / len(lengths) * 100

    print(f"Safe prompt_max_length: {max_length} tokens")
    print(f"This would truncate {n_truncated} examples ({percent_truncated:.3f}%) out of {len(lengths)}")

    return max_length

def build_nested_shots(subset_df, label_col, sizes):
    """
    Takes a DataFrame subset and creates nested shot subsets of increasing sizes.
    Ensures first occurrence of each label is prioritized for balanced representation.
    """
    labels_seen = set()
    first_occurrences = []
    by_label = defaultdict(deque)

    for idx, row in subset_df.iterrows():
        label = row[label_col]
        if label not in labels_seen:
            first_occurrences.append((idx, label))
            labels_seen.add(label)
        else:
            by_label[label].append(idx)

    singles_indices = {label: [idx] for idx, label in first_occurrences}
    
    singles_dfs = {
        label: subset_df.loc[idxs] for label, idxs in singles_indices.items()
    }

    label_order = [label for _, label in first_occurrences]
    reordered_indices = [idx for idx, _ in first_occurrences]

    while any(by_label[l] for l in label_order):
        for l in label_order:
            if by_label[l]:
                reordered_indices.append(by_label[l].popleft())

    reordered_df = subset_df.loc[reordered_indices]

    nested_dfs = {
        size: reordered_df.iloc[:size].copy() 
        for size in sizes 
        if size <= len(reordered_df)
    }

    return singles_dfs, nested_dfs

def test_run(model: Any, dataloader: Any, tokenizer: Any, dataset_type: str) -> Tuple[List[str], List[str]]:
    """
    Generates predictions using a single batch for testing.

    Parameters
    ----------
    model: Any
        An instance of a model.
    dataloader: Any
        An instance of a dataloader.
    tokenizer:
        An instance of a tokenizer.
    dataset_type: str
        The type of the dataset.

    Returns
    -------
    Tuple[List[str], List[str]]
        A tuple containing two lists:
            - predictions: A list of strings containing the predictions of the model.
            - gold_labels: A list of strings containing the equivalent gold labels.
    """
    dataset_type=dataset_type.split('_')[0]
    labels = get_labels(dataset_type=dataset_type)
    batch = next(iter(dataloader))

    input_ids_batch = batch["input_ids"].to(model.device) # Move to GPU
    attention_mask_batch = batch["attention_mask"].to(model.device) # Move to GPU
    gold_labels_batch = batch["labels"] # Keep to CPU

    batch_probs, _ = get_model_probs(batch_input_ids=input_ids_batch,
                                  batch_attention_mask=attention_mask_batch,
                                  dataset_type=dataset_type,
                                  model=model,
                                  tokenizer=tokenizer)
    
    batch_pred_indices = torch.argmax(batch_probs, dim=1)
    batch_pred_labels = [labels[i] for i in batch_pred_indices]
    
    return batch_pred_labels, gold_labels_batch, batch_probs


def load_checkpoint(checkpoint_path):
    """
    Loads the file with checkpoint using torch.

    Parameters
    ----------
    checkpoint_path: str
        The path to the file.

    Returns
    -------
    predicted_labels: list
        A list with the predictions of the model.
    gold_labels: list
        A list with the gold labels.
    all_probs: list
        A list of lists with the probabilities per label
    all_log_scores: list
        A list of lists with the summed log-probabilities per label, before normalizing.
        Empty for checkpoints saved before this was added.
    start_batch: int
        The batch where the evaluation will continue from.
    """
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path)
        predicted_labels = checkpoint["predicted_labels"]
        gold_labels = checkpoint["gold_labels"]
        all_probs = checkpoint['all_probs']
        all_log_scores = checkpoint.get('all_log_scores', [])
        start_batch = checkpoint['batch_no']
        print(f"Checkpoint found.")
    else:
        gold_labels, predicted_labels, all_probs, all_log_scores = [], [], [], []
        start_batch = 0
        print("No checkpoint found.")
    return predicted_labels, gold_labels, all_probs, all_log_scores, start_batch


def is_finished(checkpoint_path: str, dataset_length: int) -> bool:
    """
    Checks if a checkpoint of the fixed code exists and has a prediction for every example of the dataset.
    """
    if not os.path.exists(checkpoint_path):
        return False
    checkpoint = torch.load(checkpoint_path)
    # Checkpoints from before the attention mask fix have no 'all_log_scores', so they count as not finished
    return 'all_log_scores' in checkpoint and len(checkpoint["predicted_labels"]) == dataset_length


def hf_login(token_name: str = "HF_TOKEN") -> None:
    """
    Detects environment and logins to HuggingFace. Can handle local from a .env file as well as secrets from Google Colab and Kaggle.

    Parameters
    ----------
    token_name: str
        The name of the token. 'HF_TOKEN' by default

    Returns
    -------
    None
    """
    from dotenv import load_dotenv
    load_dotenv()
    token = os.getenv(token_name)

    if token is None:
        try:
            from google.colab import userdata
            token = userdata.get(token_name)
        except:
            pass

        try:
            from kaggle_secrets import UserSecretsClient
            user_secrets = UserSecretsClient()
            token = user_secrets.get_secret(token_name)
        except:
            pass

    login(token=token)
    

def evaluate_metrics(gold_labels: list, predicted_labels: list, params: dict) -> None:
    """
    Evaluates and displays the following metrics: Accuracy, F1-Score, Matthew;s Correlation Coefficient, Cohen's Kappa.
    Also plots the confusion matrix.

    Parameters
    ----------
    gold_labels: list
        A list of the gold labels
    predicted_labels: list
        A list with the labels that were predicted
    params: dict
        A dictionary containing information regarding 'dataset_type', 'model_id', 'quantization' and 'training_mode'

    Returns
    -------
    None
    """
    acc = accuracy_score(y_true=gold_labels, y_pred=predicted_labels)
    precision = precision_score(y_true=gold_labels, y_pred=predicted_labels, average='macro')
    recall = recall_score(y_true=gold_labels, y_pred=predicted_labels, average='macro')
    f1 = f1_score(y_true=gold_labels, y_pred=predicted_labels, average='macro')
    mcc = matthews_corrcoef(y_true=gold_labels, y_pred=predicted_labels)
    kappa = cohen_kappa_score(y1=gold_labels, y2=predicted_labels)
    
    display_labels = get_labels(dataset_type=params['dataset_type'].split('_')[0])
    
    print(f"Accuracy: {acc:.4f}.\n",
          f"Precision: {precision:.4f}.\n"
          f"Recall: {recall:.4f}.\n"
          f"F1 Score: {f1:.4f}.\n",
          f"Matthew's Correlation Coefficient: {mcc:.4f}.\n",
          f"Cohen's Kappa Score: {kappa:.4f}.")
    
    cm = confusion_matrix(y_true=gold_labels, y_pred=predicted_labels, labels=display_labels)
    cm_display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
    cm_display.plot(cmap="Blues")
    plt.title(f"model: {params['model_id']} \n quantized: {params['quantization']} \n training mode: {params['training_mode']}")

def get_metrics(gold_labels: list, predicted_labels: list, params: dict, ax) -> None:
    """
    Evaluates and displays the following metrics: Accuracy, F1-Score, Matthew;s Correlation Coefficient, Cohen's Kappa.
    Also plots the confusion matrix.

    Parameters
    ----------
    gold_labels: list
        A list of the gold labels
    predicted_labels: list
        A list with the labels that were predicted
    params: dict
        A dictionary containing information regarding 'dataset_type', 'model_id', 'quantization' and 'training_mode'

    Returns
    -------
    None
    """
    acc = accuracy_score(y_true=gold_labels, y_pred=predicted_labels)
    precision = precision_score(y_true=gold_labels, y_pred=predicted_labels, average='macro')
    recall = recall_score(y_true=gold_labels, y_pred=predicted_labels, average='macro')
    f1 = f1_score(y_true=gold_labels, y_pred=predicted_labels, average='macro')
    mcc = matthews_corrcoef(y_true=gold_labels, y_pred=predicted_labels)
    kappa = cohen_kappa_score(y1=gold_labels, y2=predicted_labels)
    
    display_labels = get_labels(dataset_type=params['dataset_type'].split('_')[0])

    cm = confusion_matrix(
        y_true=gold_labels,
        y_pred=predicted_labels,
        labels=display_labels
    )

    cm_display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
    cm_display.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{params['training_mode']}", fontsize=10)

    return acc, precision, recall, f1, mcc, kappa


class MyDataset(Dataset):

    def __init__(self, dataframe, tokenizer, dataset_type, prompt_max_length, label_max_length, kind, examples, training=False):
        self.dataframe = dataframe
        self.tokenizer = tokenizer
        self.dataset_type = dataset_type.split('_')[0]
        self.prompt_max_length = prompt_max_length
        self.label_max_length = label_max_length
        self.training = training
        self.kind = kind
        self.examples = examples

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        item = self.dataframe.iloc[idx]
        gold_label = item['label']
        messages = make_prompt(row=item, dataset_type=self.dataset_type, kind=self.kind, examples=self.examples)

        raw_prompt_string = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False  # ignored by models without a thinking mode
        )

        encoding = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                truncation=True,
                padding="max_length",
                max_length=self.prompt_max_length,
                return_tensors="pt"
            )

        # Tokenise gold label for training
        gold_label_ids = self.tokenizer(
        gold_label,
        truncation=True,
        padding="max_length",
        max_length=self.label_max_length,
        add_special_tokens=False,
        return_tensors="pt"
        )
        
        return {"input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels_ids": gold_label_ids["input_ids"].squeeze(),
            "labels": gold_label,
            "formatted_prompt": raw_prompt_string}
    

def detect_env() -> str:
    """
    Detects the environment. Works for Google Colab, Kaggle and local environments.

    Returns
    -------
    str
        one of 'colab', 'kaggle', 'local'
    """
    
    if 'KAGGLE_KERNEL_RUN_TYPE' in os.environ:
        return 'kaggle'
    
    try:
        import google.colab
        return 'colab'
    except ImportError:
        pass
    return 'local'


def create_checkpoint_path(params: dict) -> str:
    """
    Creates a path string to a checkpoint file.

    If run in Google colab, it creates a folder named 'eval_checkpoints' to save the file there.
    If run in Kaggle, file is saved in '/kaggle/working'.
    If run locally, file is saved in the current worrking folder.

    Parameters
    ----------
    model_id: str
        The name of the model being used.
    name: str
        The type of evaluation being done. Example: 'scitail_zero_shot'

    Returns
    -------
    str:
        The path to the file.
    """

    env = detect_env()
    model_id = params['model_id']
    dataset_type = params['dataset_type']
    training_mode = params['training_mode'].replace(' ', '_')
    seed_idx = f"_{params['seed_idx']}" if params['seed_idx'] is not None else ''

    filename = f"checkpoint_{dataset_type}_{model_id.split('/')[1]}_{training_mode}{seed_idx}.pt".replace('-', '_')

    if env == 'colab':
        checkpoint_dir = "/content/drive/MyDrive/eval_checkpoints"
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint_path = os.path.join(checkpoint_dir, filename)
    elif env == 'kaggle':
        checkpoint_dir = "/kaggle/working"
        checkpoint_path = os.path.join(checkpoint_dir, filename)
    elif env == 'local':
        script_dir = os.path.dirname(os.path.abspath(__file__))
        checkpoint_dir = os.path.join(script_dir, 'checkpoints')
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint_path = os.path.join(checkpoint_dir, filename)

    return checkpoint_path


def get_labels(dataset_type: str) -> List[str]:
    """
    Return a list of the class labels given a dataset_type.

    Parameters
    ----------
    dataset_type: str
        The type of the dataset. One of 'mnli', 'qnli', 'scitail'.

    Returns
    -------
    labels: List[str]
        The labels associated with the specified dataset.
    """
    dataset_type=dataset_type.split('_')[0]
    if dataset_type == "mnli":
        labels = ['contradiction', 'neutral', 'entailment']
    elif dataset_type == "qnli":
        labels = ['entailment', 'not entailment']
    elif dataset_type == 'scitail':
        labels = ['entails', 'neutral']
    else:
        raise ValueError(f"Invalid type: {dataset_type}. Choose one of 'mnli', 'qnli' or 'scitail'.")
    return labels


def get_model_probs(batch_input_ids: torch.Tensor, batch_attention_mask: torch.Tensor,
                    model: Any, tokenizer: Any, dataset_type: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Scores every label for each prompt of the batch.

    The prompt runs through the model once. Each label then continues from a copy of the cache, with an
    attention mask that keeps hiding the padding of the prompt.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        - probs: The normalized probability of each label, (batch size, number of labels)
        - log_scores: The summed log-probability of the tokens of each label, before normalizing
    """
    labels = get_labels(dataset_type=dataset_type)
    batch_size = batch_input_ids.size(0)
    device = batch_input_ids.device
    label_ids = [tokenizer.encode(label, add_special_tokens=False) for label in labels]

    label_scores = []
    with torch.no_grad():
        prompt_outputs = model(input_ids=batch_input_ids, attention_mask=batch_attention_mask, use_cache=True, logits_to_keep=1)
        first_token_log_probs = F.log_softmax(prompt_outputs.logits[:, -1, :].float(), dim=-1)

        for label_tokens in label_ids:
            label_score = first_token_log_probs[:, label_tokens[0]].clone()

            # Labels with more than one token: feed all tokens but the last and score the ones that follow
            if len(label_tokens) > 1:
                previous_tokens = torch.tensor([label_tokens[:-1]] * batch_size, device=device)
                label_mask = torch.ones_like(previous_tokens, dtype=batch_attention_mask.dtype)
                label_outputs = model(input_ids=previous_tokens,
                                      attention_mask=torch.cat([batch_attention_mask, label_mask], dim=1),
                                      past_key_values=copy.deepcopy(prompt_outputs.past_key_values),
                                      use_cache=True)
                next_log_probs = F.log_softmax(label_outputs.logits.float(), dim=-1)
                for position, token_id in enumerate(label_tokens[1:]):
                    label_score += next_log_probs[:, position, token_id]

            label_scores.append(label_score)

    log_scores = torch.stack(label_scores, dim=1)
    if not torch.isfinite(log_scores).all():
        raise ValueError("Some scores are not numbers. The model may not work in float16.")
    probs = torch.softmax(log_scores, dim=1)
    return probs, log_scores


def score_with_shared_examples(dataset: pandas.DataFrame, examples: str, dataset_type: str, model: Any,
                               tokenizer: Any, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Same scores as get_model_probs, for a whole few-shot setup at once and without any padding.

    All prompts of a setup start with the same demonstration examples, so that part runs through the model
    once and every batch continues from a copy of its cache. Each batch has only prompts of the same length,
    so nothing needs padding.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        probs and log_scores as in get_model_probs, in the order of the dataset
    """
    labels = get_labels(dataset_type=dataset_type)
    label_ids = [tokenizer.encode(label, add_special_tokens=False) for label in labels]

    prompts = [
        tokenizer.apply_chat_template(make_prompt(row, dataset_type, 'few_shot', examples), tokenize=False,
                                      add_generation_prompt=True, enable_thinking=False)
        for _, row in dataset.iterrows()
    ]
    prompt_ids = tokenizer(prompts, add_special_tokens=False)["input_ids"]

    # Cut the longest 0.2% of the prompts, exactly as compute_safe_max_length and MyDataset do
    max_length = int(numpy.percentile([len(ids) for ids in prompt_ids], 100 * (1 - 0.002)))
    if tokenizer.truncation_side == 'left':
        prompt_ids = [ids[-max_length:] for ids in prompt_ids]
    else:
        prompt_ids = [ids[:max_length] for ids in prompt_ids]

    # The tokens that all prompts share. The first and last in sorted order differ the earliest.
    first_prompt, last_prompt = min(prompt_ids), max(prompt_ids)
    shared_length = 0
    while shared_length < min(len(first_prompt), len(last_prompt)) and first_prompt[shared_length] == last_prompt[shared_length]:
        shared_length += 1
    # Every prompt needs at least one token of its own
    shared_length = min(shared_length, min(len(ids) for ids in prompt_ids) - 1)

    rows_by_length = defaultdict(list)
    for row_number, ids in enumerate(prompt_ids):
        rows_by_length[len(ids)].append(row_number)
    # Longest first, so that if the GPU memory is not enough it fails at the start
    batches = [
        rows[start:start + batch_size]
        for _, rows in sorted(rows_by_length.items(), reverse=True)
        for start in range(0, len(rows), batch_size)
    ]

    log_scores = torch.zeros(len(prompt_ids), len(labels))
    with torch.no_grad():
        shared_tokens = torch.tensor([first_prompt[:shared_length]], device=model.device)
        shared_cache = model(input_ids=shared_tokens, use_cache=True, logits_to_keep=1).past_key_values

        for rows in tqdm(batches, desc="Evaluating", unit="batch"):
            batch_cache = copy.deepcopy(shared_cache)
            # Repeat the cache once per prompt of the batch
            batch_cache.reorder_cache(torch.zeros(len(rows), dtype=torch.long, device=model.device))
            question_tokens = torch.tensor([prompt_ids[row_number][shared_length:] for row_number in rows], device=model.device)
            prompt_outputs = model(input_ids=question_tokens, past_key_values=batch_cache, use_cache=True, logits_to_keep=1)
            first_token_log_probs = F.log_softmax(prompt_outputs.logits[:, -1, :].float(), dim=-1)

            for label_number, label_tokens in enumerate(label_ids):
                label_score = first_token_log_probs[:, label_tokens[0]].clone()
                if len(label_tokens) > 1:
                    previous_tokens = torch.tensor([label_tokens[:-1]] * len(rows), device=model.device)
                    label_outputs = model(input_ids=previous_tokens,
                                          past_key_values=copy.deepcopy(prompt_outputs.past_key_values),
                                          use_cache=True)
                    next_log_probs = F.log_softmax(label_outputs.logits.float(), dim=-1)
                    for position, token_id in enumerate(label_tokens[1:]):
                        label_score += next_log_probs[:, position, token_id]
                log_scores[rows, label_number] = label_score.cpu()
            if not torch.isfinite(log_scores[rows]).all():
                raise ValueError("Some scores are not numbers. The model may not work in float16.")

    return torch.softmax(log_scores, dim=1), log_scores


def load_model(model_id: str, **model_options) -> Tuple[Any, Any]:
    """
    Loads a model in 8-bit and its tokenizer, ready for scoring.

    Stops if some weights are missing from the downloaded files, because the library would otherwise
    fill them with random numbers and only show a warning.
    """
    # Ministral 3 also reads images, and the library has no text-only class for its files
    model_class = AutoModelForImageTextToText if 'Ministral-3' in model_id else AutoModelForCausalLM
    model, loading_info = model_class.from_pretrained(
        model_id,
        device_map="auto",
        quantization_config=BitsAndBytesConfig(load_in_8bit=True),
        attn_implementation="eager",
        output_loading_info=True,
        **model_options
    )
    if loading_info['missing_keys']:
        raise ValueError(f"{model_id}: weights missing from the files, for example {sorted(loading_info['missing_keys'])[:3]}")

    if 'Ministral-3' in model_id:
        # The library warns that this tokenizer splits some words wrongly without the flag
        tokenizer = AutoTokenizer.from_pretrained(model_id, fix_mistral_regex=True)
        # The original template adds a long system prompt with today's date, which the other models do not get.
        # This is the same format without it.
        tokenizer.chat_template = "{{ bos_token }}{% for message in messages %}[INST]{{ message['content'] }}[/INST]{% endfor %}"
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model.eval()
    return model, tokenizer

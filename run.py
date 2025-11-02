import re
import unicodedata
import datasets
import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict
import random
import ast
from transformers import BertTokenizerFast
from transformers import DataCollatorForTokenClassification
from transformers import AutoModelForTokenClassification
import json
import seqeval
import evaluate
from transformers import pipeline

evalFile = True


# from google.colab import drive
# drive.mount('/content/drive/')
# pathFiles = '/content/drive/MyDrive/nlpP/'
pathFiles = ''

label_list = ['literal', 'idiom']
labels = ['literal', 'idiom']
id2label = {
    str(i): label for i, label in enumerate(label_list)
}
label2id = {
    label: str(i) for i, label in enumerate(label_list)
}

config = json.load(open(pathFiles+"ner_model_ITALIANXXL/config.json"))
config["id2label"] = id2label
config["label2id"] = label2id
json.dump(config, open(pathFiles+"ner_model_ITALIANXXL/config.json", "w"))

model_fine_tuned = AutoModelForTokenClassification.from_pretrained(
    pathFiles+"ner_model_ITALIANXXL")
tokenizer = BertTokenizerFast.from_pretrained(pathFiles+"tokenizer_ITALIANXXL")

nlp = pipeline("ner", model=model_fine_tuned, tokenizer=tokenizer)


# example = ["Non mi piace avere sempre il mestolo in mano ma a volte è necessario","Vorrei che non fosse sempre tra i piedi"]
# df = pd.read_csv(pathFiles+'eval.csv')


if evalFile == True:
    df = pd.read_csv(pathFiles+'eval.csv')
else:
    df = pd.read_csv(pathFiles+'outputWOlabels.csv')
    df = df.drop(columns='indices')


dfItalian = df[df['language'] == 'it']

example_italian = list(dfItalian['sentence'])
tokenized_words = list(dfItalian['tokenized_sentence'])
tokenized_words = [ast.literal_eval(s) for s in tokenized_words]

ner_results_italian = nlp(example_italian)

print("First model loaded and predictions calculated.")


def get_words_and_tags(tokens):
    tag_map = {'literal': 0, 'idiom': 1}

    words = []
    tag_ids = []
    current_word = ""
    current_tag = None

    for token in tokens:
        word = token['word']
        tag = token['entity']

        if word.startswith("##"):
            current_word += word[2:]
        else:
            if current_word:
                words.append(current_word)
                # fallback -1 if unknown tag
                tag_ids.append(tag_map.get(current_tag, -1))
            current_word = word
            current_tag = tag

    if current_word:
        words.append(current_word)
        tag_ids.append(tag_map.get(current_tag, -1))

    return words, tag_ids


def output_parser(ner_tgs):
    output = []
    for i in range(len(ner_tgs)):
        if ner_tgs[i] == 1:
            output.append(i)
    if output == []:
        output.append(-1)
    return output


def normalize_token(token):
    token = token.lower().replace(" ", "")
    token = re.sub(r"[‘’`´]", "'", token)
    token = re.sub(r"[“”]", '"', token)
    token = token.replace(",", "").replace(".", "")
    token = unicodedata.normalize('NFD', token)
    token = ''.join([c for c in token if not unicodedata.combining(c)])
    return token


def align_classification(tokens1, classification1, tokens2):
    classification2 = []
    i1, i2 = 0, 0
    len1, len2 = len(tokens1), len(tokens2)

    while i1 < len1 and i2 < len2:
        norm_t1 = normalize_token(tokens1[i1])
        norm_t2 = normalize_token(tokens2[i2])

        # Try accumulating tokens1 tokens to match tokens2[i2]
        concat_t1 = ''
        j1 = i1
        while j1 < len1 and len(normalize_token(concat_t1)) < len(norm_t2):
            concat_t1 += tokens1[j1]
            j1 += 1
        while normalize_token(concat_t1) != norm_t2 and j1 < len1:
            concat_t1 += tokens1[j1]
            j1 += 1

        # Try accumulating tokens2 tokens to match tokens1[i1]
        concat_t2 = ''
        j2 = i2
        while j2 < len2 and len(normalize_token(concat_t2)) < len(norm_t1):
            concat_t2 += tokens2[j2]
            j2 += 1
        while normalize_token(concat_t2) != norm_t1 and j2 < len2:
            concat_t2 += tokens2[j2]
            j2 += 1

        # Decide which side matched better
        if normalize_token(concat_t1) == norm_t2:
            # tokens1 tokens from i1 to j1-1 align with tokens2[i2]
            segment_labels = classification1[i1:j1]
            label = max(set(segment_labels),
                        key=segment_labels.count) if segment_labels else 0
            classification2.append(label)
            i1 = j1
            i2 += 1
        elif normalize_token(concat_t2) == norm_t1:
            # tokens2 tokens from i2 to j2-1 align with tokens1[i1]
            label = classification1[i1]
            length = j2 - i2
            classification2.extend([label]*length)
            i1 += 1
            i2 = j2
        else:
            # fallback: align one-to-one with tokens1 label
            classification2.append(classification1[i1])
            i1 += 1
            i2 += 1

    # If leftover tokens2, assign last known label or 0
    last_label = classification1[-1] if classification1 else 0
    while i2 < len2:
        classification2.append(last_label)
        i2 += 1

    return classification2


def parser(results):
    if type(results) == str:
        words, tags = get_words_and_tags(results)
        tags = output_parser(tags)
        return words, tags
    else:
        wordsList = []
        TagsList = []
        for ind in range(len(results)):
            words, tags = get_words_and_tags(results[ind])
            tags = align_classification(words, tags, tokenized_words[ind])

            tags = output_parser(tags)
            wordsList.append(words)
            TagsList.append(tags)
        return wordsList, TagsList


words_italian, tags_italian = parser(ner_results_italian)


config = json.load(open(pathFiles+"ner_model_TURKISH/config.json"))
config["id2label"] = id2label
config["label2id"] = label2id
json.dump(config, open(pathFiles+"ner_model_TURKISH/config.json", "w"))

model_fine_tuned = AutoModelForTokenClassification.from_pretrained(
    pathFiles+"ner_model_TURKISH")
tokenizer = BertTokenizerFast.from_pretrained(pathFiles+"tokenizer_TURKISH")

nlp = pipeline("ner", model=model_fine_tuned, tokenizer=tokenizer)

dfTurkish = df[df['language'] == 'tr']

example_turkish = list(dfTurkish['sentence'])
tokenized_words = list(dfTurkish['tokenized_sentence'])
tokenized_words = [ast.literal_eval(s) for s in tokenized_words]

ner_results_turkish = nlp(example_turkish)

print("Second model loaded and predictions calculated.")

words_turkish, tags_turkish = parser(ner_results_turkish)
# words, tags = get_words_and_tag_ids_merge_apostrophe(ner_results)

output = tags_turkish+tags_italian

if evalFile:
    df['indices'] = output
    df.to_csv(pathFiles+'evalWithPredictions.csv')
else:
    df['indices'] = output
    df.to_csv(pathFiles+'outputWOlabelsWithPredictions.csv')

print("Output file saved.")

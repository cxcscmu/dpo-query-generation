from tqdm import tqdm

from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
import torch
import json
import math
import random

import pickle

random.seed(17121998)

after_dpo = "/data/group_data/cx_group/query_generation_data/paper_release_data/40M_cweb_sample/selections/ranker-dpo/random/250K/generated_queries/query_generator_llama.jsonl"
before_dpo = (
    "/data/user_data/jmcoelho/datasets/llama_generator/query_generation_llama.jsonl"
)


# def get_distributon(dataset_path, sample_size=10000):
#     pairs = []
#     with open(dataset_path, "r") as f:
#         for line in f:
#             example = json.loads(line.strip())
#             query = example["query"]
#             positive = example["metadata"]["doc_a"]
#             pairs.append((query, positive))

#     print(pairs[0])
#     pairs = random.sample(pairs, sample_size)

#     tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-reranker-v2-m3")
#     model = AutoModelForSequenceClassification.from_pretrained(
#         "BAAI/bge-reranker-v2-m3"
#     )
#     model = model.to("cuda")
#     model.eval()

#     def batch(data, batch_size):
#         for i in range(0, len(data), batch_size):
#             yield data[i : i + batch_size]

#     all_scores = []
#     BS = 500
#     with torch.no_grad():
#         for sample in tqdm(batch(pairs, BS), total=math.ceil(len(pairs) / BS)):
#             inputs = tokenizer(
#                 sample,
#                 padding=True,
#                 truncation=True,
#                 return_tensors="pt",
#                 max_length=512,
#             )
#             inputs = {key: value.to("cuda") for key, value in inputs.items()}
#             sample_scores = (
#                 model(**inputs, return_dict=True)
#                 .logits.view(
#                     -1,
#                 )
#                 .float()
#                 .cpu()
#                 .tolist()
#             )
#             all_scores.extend(sample_scores)

#     return all_scores


import seaborn as sns
import matplotlib.pyplot as plt


def plot_kde(d1, d2, output_file, fsize):
    """
    Plot KDE of two distributions and save as PDF.

    Args:
    d1 (list): First distribution.
    d2 (list): Second distribution.
    output_file (str): Path to save the output PDF.
    fsize (int): Font size to apply to all text elements.
    """

    plt.rcParams.update(
        {
            "font.size": fsize,  # General text
            "axes.titlesize": fsize,  # Title of axes
            "axes.labelsize": fsize,  # Axis labels
            "xtick.labelsize": fsize,  # X-tick labels
            "ytick.labelsize": fsize,  # Y-tick labels
            "legend.fontsize": fsize,  # Legend font size
        }
    )

    plt.figure(figsize=(4, 4))
    sns.kdeplot(d1, label="After DPO", shade=True, color="#FDB515")  # Gold Thread
    sns.kdeplot(d2, label="Before DPO", shade=True, color="#008F91")  # Teal Thread
    plt.legend()
    plt.xlabel("Reward(q,d)")
    plt.ylabel("Density")
    plt.subplots_adjust(left=0.15, right=0.95, bottom=0.15, top=0.9)
    plt.savefig(output_file, bbox_inches="tight")
    plt.close()


F_SIZE = 16


# d1 = get_distributon(after_dpo)
# d2 = get_distributon(before_dpo)

# with open("temp1.pkl", "wb") as h:
#     pickle.dump(d1, h, protocol=pickle.HIGHEST_PROTOCOL)

# with open("temp2.pkl", "wb") as h:
#     pickle.dump(d2, h, protocol=pickle.HIGHEST_PROTOCOL)

with open("temp1.pkl", "rb") as h:
    d1 = pickle.load(h)

with open("temp2.pkl", "rb") as h:
    d2 = pickle.load(h)

# Save the KDE plot as a PDF
plot_kde(d1, d2, f"kde_plot_{F_SIZE}_square.pdf", F_SIZE)


def plot_line_chart(output_file, fsize):
    """
    Plot a line chart with two lines using Seaborn and save as PDF.

    Args:
        output_file (str): Path to save the output PDF.
        fsize (int): Font size to apply to all text elements.
    """
    # Update font settings for consistency
    plt.rcParams.update(
        {
            "font.size": fsize,  # General text
            "axes.titlesize": fsize,  # Title of axes
            "axes.labelsize": fsize,  # Axis labels
            "xtick.labelsize": fsize,  # X-tick labels
            "ytick.labelsize": fsize,  # Y-tick labels
            "legend.fontsize": fsize,  # Legend font size
        }
    )

    # Create a new figure with the specified size
    plt.figure(figsize=(4, 4))

    # Define x values (numeric) and corresponding y values for both lines
    x_values = [500000, 750000, 1000000]
    y_ranker = [0.3548, 0.3675, 0.3727]  # Ranker-DPO
    y_gpt = [0.3513, 0.3691, 0.3795]  # GPT-DPO

    # Plot the two lines using Seaborn's lineplot
    sns.lineplot(
        x=x_values, y=y_ranker, marker="o", label="Ranker-DPO", color="#009647"
    )
    sns.lineplot(x=x_values, y=y_gpt, marker="o", label="GPT-DPO", color="#EF3A47")

    # Set axis labels
    plt.xlabel("Training Pairs")
    plt.ylabel("MRR@100")

    # Replace numeric x-axis ticks with formatted labels
    plt.xticks(x_values, ["500K", "750K", "1M"])

    # Display the legend
    plt.legend()

    # Adjust layout and save the figure as PDF
    plt.tight_layout()
    plt.subplots_adjust(left=0.15, right=0.95, bottom=0.15, top=0.9)
    plt.savefig(output_file, bbox_inches="tight")
    plt.close()


plot_line_chart(f"line_chart_{F_SIZE}_square.pdf", F_SIZE)

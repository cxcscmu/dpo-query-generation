import json
import random
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

random.seed(17121998)


def gumbel_noise():
    """Generate Gumbel noise."""
    return -np.log(-np.log(np.random.uniform(0, 1)))


def softmax(x, T=1.0):
    """Compute the softmax of a list of numbers."""
    x = np.array(x)  # Ensure input is a numpy array
    exp_x = np.exp(
        (x - np.max(x)) / T
    )  # Apply temperature scaling and numerical stability
    return exp_x / exp_x.sum()


def process_jsonl(file_path):
    k = 0

    # Read the JSONL file and group by positive_id
    data = defaultdict(list)
    with open(file_path, "r") as f:
        for line in f:
            record = json.loads(line.strip())
            data[record["positive_id"]].append(record)

    # Initialize subsets
    max_score_subset = []
    min_score_subset = []
    random_subset = []
    max_gumbel_subset = []
    normalized_sampling_subset = []

    for positive_id, queries in data.items():
        if len(queries) < 5:
            print(f"Warning: Positive ID {positive_id} has fewer than 5 queries.")

        # Find the query with max score
        max_query = max(queries, key=lambda x: x["score"])
        max_score_subset.append(max_query)

        # Find the query with min score
        min_query = min(queries, key=lambda x: x["score"])
        min_score_subset.append(min_query)

        # Choose a random query (here we take the first one as you suggested)
        random_query = queries[0]
        random_subset.append(random_query)

        # max-gumbel
        gumbel_queries = [
            {**query, "score_with_noise": query["score"] + gumbel_noise()}
            for query in queries
        ]
        max_gumbel_query = max(gumbel_queries, key=lambda x: x["score_with_noise"])
        max_gumbel_subset.append(max_gumbel_query)

        # Normalize scores and sample from the distribution
        scores = [query["score"] for query in queries]

        probabilities = softmax(scores, T=2)
        sampled_query = random.choices(queries, weights=probabilities, k=1)[0]
        normalized_sampling_subset.append(sampled_query)

    return (
        max_score_subset,
        min_score_subset,
        random_subset,
        max_gumbel_subset,
        normalized_sampling_subset,
    )


def calculate_score_distribution(subset):
    return [item["score"] for item in subset]


def plot_kde_distributions(
    max_scores, min_scores, rand_scores, gumbel_scores, softmax_scores, output_file
):
    plt.figure(figsize=(10, 6))

    sns.kdeplot(max_scores, label="Max Score", color="blue", fill=True, alpha=0.5)
    sns.kdeplot(min_scores, label="Min Score", color="red", fill=True, alpha=0.5)
    sns.kdeplot(rand_scores, label="Random Score", color="green", fill=True, alpha=0.5)
    sns.kdeplot(
        gumbel_scores, label="Gumbel-Max Score", color="orange", fill=True, alpha=0.5
    )
    sns.kdeplot(
        softmax_scores, label="Softmax Score", color="purple", fill=True, alpha=0.5
    )

    plt.xlabel("Score")
    plt.ylabel("Density")
    plt.title("KDE of Scores: Max, Min, and Random")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_file)
    plt.close()
    print(f"Plot saved to {output_file}")


def save_jsonl(data, output_file):
    with open(output_file, "w") as f:
        for record in data:
            f.write(json.dumps(record) + "\n")


# Example usage
file_path = "/data/user_data/jmcoelho/datasets/llama_generator/base_100k_set2/processed_with_ranker_score.jsonl"  # Path to your JSONL file
max_subset, min_subset, random_subset, max_gumbel_subset, normalized_sampling_subset = (
    process_jsonl(file_path)
)

# Calculate distributions
max_scores = calculate_score_distribution(max_subset)
min_scores = calculate_score_distribution(min_subset)
rand_scores = calculate_score_distribution(random_subset)
gumbel_scores = calculate_score_distribution(max_gumbel_subset)
softmax_scores = calculate_score_distribution(normalized_sampling_subset)

# Plot KDE distributions and save to file
plot_kde_distributions(
    max_scores,
    min_scores,
    rand_scores,
    gumbel_scores,
    softmax_scores,
    "score_distributions_kde2.png",
)

# Save subsets
save_jsonl(
    max_subset,
    "/data/user_data/jmcoelho/datasets/llama_generator/base_100k_set2/max_score_subset.jsonl",
)
# save_jsonl(
#     min_subset,
#     "/data/user_data/jmcoelho/datasets/llama_generator/min_score_subset.jsonl",
# )
# save_jsonl(
#     random_subset,
#     "/data/user_data/jmcoelho/datasets/llama_generator/random_score_subset.jsonl",
# )

# save_jsonl(
#     max_gumbel_subset,
#     "/data/user_data/jmcoelho/datasets/llama_generator/max_gumbel_score_subset.jsonl",
# )


# save_jsonl(
#     normalized_sampling_subset,
#     "/data/user_data/jmcoelho/datasets/llama_generator/softmax_score_subset.jsonl",
# )

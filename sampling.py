import numpy as np
import matplotlib.pyplot as plt

# --------------------------
# Softmax & Sampling Helpers
# --------------------------


def softmax(logits):
    exps = np.exp(logits - np.max(logits))
    return exps / np.sum(exps)


def apply_temperature(logits, T=1.0):
    return logits / (T + 1e-12)


def top_k_logits(logits, k):
    if k <= 0:
        return logits
    idx = np.argpartition(-logits, k-1)[:k]
    mask = np.ones_like(logits, dtype=bool)
    mask[idx] = False
    logits_masked = logits.copy()
    logits_masked[mask] = -1e10
    return logits_masked


def top_p_logits(logits, p=0.9):
    sorted_idx = np.argsort(-logits)
    sorted_logits = logits[sorted_idx]
    probs = softmax(sorted_logits)
    cum_probs = np.cumsum(probs)
    cutoff = np.searchsorted(cum_probs, p, side='right') + 1
    keep_idx = sorted_idx[:cutoff]
    mask = np.ones_like(logits, dtype=bool)
    mask[keep_idx] = False
    logits_masked = logits.copy()
    logits_masked[mask] = -1e10
    return logits_masked


def sample_from_logits(logits, T=1.0, top_k=None, top_p=None):
    logits = apply_temperature(logits, T)
    if top_k is not None:
        logits = top_k_logits(logits, top_k)
    if top_p is not None:
        logits = top_p_logits(logits, top_p)
    probs = softmax(logits)
    if np.isnan(probs).any() or probs.sum() == 0.0:
        probs = softmax(logits - np.max(logits))
    token = np.random.choice(len(probs), p=probs)
    return token, probs

# --------------------------
# Example and Visualization
# --------------------------


# Toy logits (can think of these as model output scores for 10 tokens)
logits = np.array([0.3, -1.0, 1.2, -1.5, 2.5, 0.8, -0.5, 0.0, 2.0, -2.0])
token_labels = [f"T{i}" for i in range(len(logits))]

# Different strategies
strategies = {
    "Plain Softmax (logits)": ("logits", logits),

    # "Temperature = 0.0": apply_temperature(logits, 0.0),
    # "Temperature = 0.7": apply_temperature(logits, 0.7),
    # "Temperature = 1.0": apply_temperature(logits, 1.0),
    # "Temperature = 2.0": apply_temperature(logits, 2.0),
    # "Temperature = 100.0": apply_temperature(logits, 100.0),

    # "Top-k (k=2)": top_k_logits(logits, 2),
    # "Top-k (k=4)": top_k_logits(logits, 4),
    # "Top-k (k=7)": top_k_logits(logits, 7),
    # "Top-k (k=7)": top_k_logits(logits, 9),

    # "Top-p (p=0.1)": top_p_logits(logits, 0.1),
    # "Top-p (p=0.7)": top_p_logits(logits, 0.7),
    # "Top-p (p=0.9)": top_p_logits(logits, 0.9),

    "T=0.0, top_k=3": ("T, top_k", sample_from_logits(logits, 0.0, top_k=3)),
    "T=0.7, top_k=7": ("T, top_k", sample_from_logits(logits, 0.7, top_k=7)),
    "T=1.0, top_p=0.1": ("T, top_p", sample_from_logits(logits, 1.0, top_p=0.1)),
    "T=2.0, top_p=0.9": ("T, top_p", sample_from_logits(logits, 2.0, top_p=0.9)),
    "T=100.0, top_p=0.5": ("T, top_p", sample_from_logits(logits, 100.0, top_p=0.5)),
}

# Plot each distribution
plt.figure(figsize=(12, 8))
for i, (title, (arg_names, result)) in enumerate(strategies.items(), 1):
    # Handle different return types
    if isinstance(result, tuple):
        # sample_from_logits returns (token, probs)
        token, probs = result
    else:
        # Direct logits array
        probs = softmax(result)

    plt.subplot(2, 3, i)
    plt.bar(token_labels, probs, color="skyblue")
    plt.title(f"{title}\n({arg_names})")
    plt.xlabel("Tokens")
    plt.ylabel("Probability")
    plt.ylim(0, 1.0)
    for j, p in enumerate(probs):
        plt.text(j, p + 0.01, f"{p:.2f}", ha="center", fontsize=8)

# plt.suptitle("Effect of Top-p on Token Distribution", fontsize=18)
plt.suptitle(
    "Effect of Temperature, Top-k, and Top-p on Token Distribution", fontsize=18)
plt.figure(figsize=(12, 8), constrained_layout=False)
# plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()

# Example sampling
token, probs = sample_from_logits(logits, T=1.0, top_k=3)
print("Sampled token index:", token)
print("Probabilities:", probs.round(3))

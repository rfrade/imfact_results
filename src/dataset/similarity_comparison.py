import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from PIL import Image
from tqdm.auto import tqdm
from transformers import AutoImageProcessor, AutoModel

import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

@torch.inference_mode()
def compute_embeddings(
    filepaths: list[str|Path],
    batch_size: int,
    model_name: str
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    embeddings = []

    #paths = df[path_col].tolist()
    paths = filepaths

    for start in tqdm(range(0, len(paths), batch_size)):
        batch_paths = paths[start:start + batch_size]

        images = [
            Image.open(path).convert("RGB")
            for path in batch_paths
        ]

        inputs = processor(
            images=images,
            return_tensors="pt",
        ).to(device)

        outputs = model(**inputs)

        # Global image representation / CLS token
        #emb = outputs.last_hidden_state[:, 0, :]
        emb = outputs.pooler_output
        emb = F.normalize(emb, dim=-1)

        # L2 normalize so dot product == cosine similarity
        # emb = torch.nn.functional.normalize(
        #    emb,
        #    p=2,
        #    dim=1,
        #)

        embeddings.append(emb.cpu())

    return torch.cat(embeddings, dim=0)


def compute_retrieval_similarities(
    cluster_id_list,
    embeddings,
    #cluster_col="cluster_id",
    chunk_size=2048,
):
    """
    For every image computes:

    similarity_first_positive:
        Maximum cosine similarity to another image
        in the same cluster.

    similarity_farthest_positive:
        Minimum cosine similarity to another image
        in the same cluster.

    similarity_first_negative:
        Maximum cosine similarity to an image
        in a different cluster.
    """
    assert len(cluster_id_list) == len(embeddings)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    embeddings = embeddings.float()
    labels = np.asarray(cluster_id_list)#df[cluster_col]

    n = len(cluster_id_list)

    first_positive = np.full(n, np.nan, dtype=np.float32)
    farthest_positive = np.full(n, np.nan, dtype=np.float32)
    first_negative = np.full(n, np.nan, dtype=np.float32)

    ref = embeddings.to(device)

    for start in tqdm(range(0, n, chunk_size)):
        end = min(start + chunk_size, n)

        query = ref[start:end]

        # Cosine similarity because embeddings are L2-normalized
        sim = query @ ref.T

        # --------------------------------------------------
        # Exclude self
        # --------------------------------------------------

        row_idx = torch.arange(end - start, device=device)
        col_idx = torch.arange(start, end, device=device)

        # Move to CPU for masking
        sim = sim.cpu()

        batch_labels = labels[start:end]

        same_cluster = torch.from_numpy(
            batch_labels[:, None] == labels[None, :]
        )

        # Mask identifying the query image itself
        self_mask = torch.zeros_like(
            same_cluster,
            dtype=torch.bool,
        )

        self_mask[
            torch.arange(end - start),
            torch.arange(start, end),
        ] = True

        # Same cluster but NOT the image itself
        positive_mask = same_cluster & ~self_mask

        negative_mask = ~same_cluster

        # --------------------------------------------------
        # Closest positive
        # --------------------------------------------------

        pos_max_sim = sim.masked_fill(
            ~positive_mask,
            -torch.inf,
        )

        pos_max = pos_max_sim.max(dim=1).values
        pos_max[pos_max == -torch.inf] = torch.nan

        # --------------------------------------------------
        # Farthest positive
        # --------------------------------------------------

        pos_min_sim = sim.masked_fill(
            ~positive_mask,
            torch.inf,
        )

        pos_min = pos_min_sim.min(dim=1).values
        pos_min[pos_min == torch.inf] = torch.nan

        # --------------------------------------------------
        # Closest negative
        # --------------------------------------------------

        neg_max_sim = sim.masked_fill(
            ~negative_mask,
            -torch.inf,
        )

        neg_max = neg_max_sim.max(dim=1).values
        neg_max[neg_max == -torch.inf] = torch.nan

        # --------------------------------------------------
        # Save
        # --------------------------------------------------

        first_positive[start:end] = pos_max.numpy()
        farthest_positive[start:end] = pos_min.numpy()
        first_negative[start:end] = neg_max.numpy()

    dict_similarities = {"sim_first_positive":first_positive,
                         "sim_farthest_positive":farthest_positive,
                         "sim_first_negative":first_negative}
    return dict_similarities

def get_dict_similarities(filepaths: list[str],
                          cluster_id_list: list[str|int],
                          model_name: str,
                          batch_size=16):

    embeddings = compute_embeddings(filepaths,
                                    batch_size,
                                    model_name=model_name)
    
    dict_similarities = compute_retrieval_similarities(
        cluster_id_list,
        embeddings,
        chunk_size=2048,
    )
    return dict_similarities

def plot_grid_similarity(datasets: list[pd.DataFrame],
                         labels: list[str]):
    for df in datasets:
        for col in ["sim_farthest_positive", "sim_first_negative"]:
            # check necessary columns exist
            assert col in df
    
    # Create a 2x2 grid
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    
    # Flatten axes for easier iteration
    axes = axes.flatten()
    
    
    # Column names for the legend
    rename_dict = {
        #'sim_first_positive': 'First Positive',
        'sim_farthest_positive': 'Farthest Positive',
        'sim_first_negative': 'First Negative'
    }
    
    for i, (ax, df) in enumerate(zip(axes, datasets)):
    
        # Select and rename columns
        df_plot = df[list(rename_dict.keys())].rename(columns=rename_dict)
    
        # KDE plot
        sns.kdeplot(data=df_plot, fill=False, ax=ax)
    
        ax.set_xlabel('Similarity')
        ax.set_ylabel('Density')
    
        # Legend
        #ax.legend(title='Similarity Type')
    
        # Label below each subplot
        ax.text(
            0.5, -0.30, labels[i],
            transform=ax.transAxes,
            ha='center',
            va='center',
            fontsize=12
        )

        mean_val = df_plot[col].mean()

        ax.axvline(
            x=mean_val,
            color=line.get_color(),
            linestyle='--',
            linewidth=1.5,
            alpha=0.8
        )

        #ax.get_legend().remove()
        
    legend = axes[0].get_legend()
    
    handles = legend.legend_handles
    labels = [text.get_text() for text in legend.get_texts()]
    
    # Remove individual legends
    for ax in axes:
        ax.get_legend().remove()
    
    # Add shared legend
    fig.legend(
        handles,
        labels,
        loc='lower center',
        bbox_to_anchor=(0.5, 0.06),
        ncol=2,
        #title='Similarity Type',
        frameon=False
    )
    
    # Adjust spacing to make room for the legend
    plt.subplots_adjust(
        top=0.75,
        bottom=0.18,
        hspace=0.45,
        wspace=0.3
    )
    
    plt.show()


from sklearn.neighbors import NearestNeighbors
import numpy as np
import hnswlib


def ball_tree_eval(train, test, k):
    """
        @param train: 2D numpy array
        @param test: 2D numpy array
        @param k: number of neighbors
    """
    neighbors = NearestNeighbors(n_neighbors=k,
                                 algorithm='ball_tree').fit(train)

    precision = []
    n = len(test)
    for j in range(n):
        expected = [(n*i + j) for i in range(k)]
        distances, indices = neighbors.kneighbors([test[j]])
        p = len(np.intersect1d(expected, indices[0])) / k
        precision.append(p)

    print("BALL TREE - TEST")
    print(f"k =  {k} - Train/Test lenght: {len(train)}/{len(test)}")
    print(f"MAP@{k}: {np.mean(precision):.2f}")
    return np.mean(precision)


def hnsw_eval(train, query_vectors, k):
    """
        runs a hnsw search.

        @param train: 2D numpy array. Vectors that will be used to build the index
        @param query_vectors: 2D numpy array. Each of the vectors will be queried against the base
        @param k: number of neighbors that each query will return

        Important parameters for HNSW. Visit: github.com/nmslib/hnswlib/blob/master/ALGO_PARAMS.md
        ef - the size of the dynamic list for the nearest neighbors (used during the search).
            Higher ef leads to more accurate but slower search.
            ef cannot be set lower than the number of queried nearest neighbors
        M - the number of bi-directional links created for every new element during construction.
            Reasonable range for M is 2-100. Higher M work better on datasets with high intrinsic
            dimensionality and/or high recall, while low M work better for datasets with low intrinsic
            dimensionality and/or low recalls. The parameter also determines the algorithm's memory consumption,
            which is roughly M * 8-10 bytes per stored element. As an example for dim=4 random vectors optimal M
            for search is somewhere around 6, while for high dimensional datasets
            (word embeddings, good face descriptors), higher M are required (e.g. M=48-64) for optimal
            performance at high recall. The range M=12-48 is ok for the most of the use cases.
            When M is changed one has to update the other parameters. Nonetheless,
            ef and ef_construction parameters can be roughly estimated by assuming
            that M*ef_{construction} is a constant.
        ef_construction - the parameter has the same meaning as ef, but controls the index_time/index_accuracy.
            Bigger ef_construction leads to longer construction, but better index quality.
            At some point, increasing ef_construction does not improve the quality of the index.
            One way to check if the selection of ef_construction was ok is to measure a recall
            for M nearest neighbor search when ef =ef_construction: if the recall is lower than 0.9,
            than there is room for improvement.
    """
    dimension = train.shape[1]
    index = hnswlib.Index(space='cosine', dim=dimension)

    # Initialize an index - the maximum number of elements should be known beforehand
    index.init_index(max_elements=train.shape[0], ef_construction=200, M=48)
    # Element insertion (can be called several times)
    print(f"building index, len(train) = {len(train)}")
    index.add_items(train)
    # Controlling the recall by setting ef:
    index.set_ef(30) # ef should always be > k

    precision = []
    n = len(query_vectors)

    print("HNSW - TEST")
    print(f"k = {k} - Train/Test lenght: {len(train)}/{len(query_vectors)}")

    correct_ids = []
    incorrect_ids = []

    for j in range(n):
        # get the expected arrays
        expected = [(n*i + j) for i in range(k)]
        labels, distances = index.knn_query(query_vectors[j], k)

        intersection = np.intersect1d(expected, labels[0])
        p = len(intersection) / k
        if p == 1:
            correct_ids.append(j)
        if p == 0:
            incorrect_ids.append(j)

        precision.append(p)

    print(f"MAP@{k}: {np.mean(precision):.2f}")
    return np.mean(precision)


class BallTreeSearch:

    def __init__(self, train, k=1):
        self.neighbors = NearestNeighbors(n_neighbors=k,
                                     algorithm='ball_tree').fit(train)

    def knn_search(self, vector, k=1):
        return self.neighbors.kneighbors([vector])


class HSNW_Search:

    def __init__(self, train):
        dimension = train.shape[1]
        index = hnswlib.Index(space='cosine', dim=dimension)

        # Initialize an index - the maximum number of elements should be known beforehand
        index.init_index(max_elements=train.shape[0], ef_construction=200, M=48)
        # Element insertion (can be called several times)
        print(f"building index, len(train) = {len(train)}")
        index.add_items(train)
        # Controlling the recall by setting ef:
        index.set_ef(30)  # ef should always be > k
        self.index = index

    def knn_query(self, vector, k=1):
        return self.index.knn_query(vector, k)



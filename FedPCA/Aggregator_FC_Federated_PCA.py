from .FC_Federated_PCA import FCFederatedPCA
from .utils import data_print
import  numpy as np
from .Steps import Step
import scipy as sc
import scipy.sparse.linalg as lsa
import scipy.linalg as la
from .shared_functions import eigenvector_convergence_checker
from .algo_params import QR, PCA_TYPE
from . import shared_functions as sh
#from .COParams import COParams

class AggregatorFCFederatedPCA(FCFederatedPCA):
    def __init__(self, k, n_iter, random_seed=None):
        self.dummy = None
        self.coordinator = True
        FCFederatedPCA.__init__(
            self,
            k=k,
            n_iter=n_iter,
            random_seed=random_seed,
        )
        
        self.n_iter = n_iter
        self.k = k
        self.total_samples = None
        self.orthonormalisation_done = False
        self.perc_highly_var = None

    @staticmethod
    def _canonical_qr(matrix):
        """Return Q with non-negative diagonal entries in R."""
        q_matrix, r_matrix = la.qr(matrix, mode="economic")
        signs = np.where(np.diag(r_matrix) < 0.0, -1.0, 1.0)
        return q_matrix * signs
   
    def unify_row_names(self, incoming):
        '''
        Make sure the clients use a set of common row names.
        Make sure the maximal fraction of NAs is not exceeded.

        Parameters
        ----------
        incoming Incoming data object from clients

        Returns
        -------

        '''
        data_print(incoming)
        mysample_count = 0
        myintersect = set(incoming[0][COParams.ROW_NAMES.n])

        nandict = {}
        for s in incoming:
            for n, v in zip(s[COParams.ROW_NAMES.n], s[COParams.NAN.n]):
                if n in nandict:
                    nandict[n] = nandict[n]+v
                else:
                    nandict[n] = v
            myintersect = myintersect.intersection(set(s[COParams.ROW_NAMES.n]))
            mysample_count = s[COParams.SAMPLE_COUNT.n]+mysample_count

        select = []
        for n in nandict:
            fract = nandict[n]/mysample_count
            if fract<=self.max_nan_fraction:
                select.append(n)

        data_print(select)
        myintersect = myintersect.intersection(set(select))
        self.total_sampels = mysample_count
        self.out = {COParams.PCS.n: self.k, COParams.SEND_PROJ: self.send_projections}
        newrownames = list(myintersect)
        self.out[COParams.ROW_NAMES.n] = newrownames

        values_per_row = []
        for n in newrownames:
            values_per_row.append(mysample_count-nandict[n])
        self.values_per_row = values_per_row
        data_print(newrownames)
        data_print(values_per_row)
        print('[API] [COORDINATOR] row names identified!')

    def compute_means(self, global_sums, valid_counts):
        global_sums = np.asarray(global_sums, dtype=np.float64)
        valid_counts = np.rint(
            np.asarray(valid_counts, dtype=np.float64)
        ).astype(np.int64)

        if global_sums.shape != valid_counts.shape:
            raise ValueError(
                "Global sums and valid counts have different shapes: "
                f"{global_sums.shape} vs {valid_counts.shape}"
            )
        if np.any(valid_counts <= 0):
            bad = np.flatnonzero(valid_counts <= 0)
            raise ValueError(
                f"{bad.size} features have no observed genotype values"
            )

        means = global_sums / valid_counts
        self.values_per_row = valid_counts
        self.feature_counts = valid_counts
        self.out = {"MEANS": means}
        self.number_of_samples = self.total_samples

        print("TOTAL_SAMPLES:", self.total_samples)
        print(
            "Per-feature valid counts: "
            f"min={int(valid_counts.min())}, "
            f"max={int(valid_counts.max())}"
        )
        return self.out

    def compute_std(self, global_sum_of_squares):
        sum_of_squares = np.asarray(
            global_sum_of_squares,
            dtype=np.float64,
        )
        valid_counts = np.asarray(self.feature_counts, dtype=np.int64)

        if sum_of_squares.shape != valid_counts.shape:
            raise ValueError(
                "Sum-of-squares and valid counts have different shapes: "
                f"{sum_of_squares.shape} vs {valid_counts.shape}"
            )

        # Small negative values can arise from numerical aggregation noise.
        sum_of_squares = np.maximum(sum_of_squares, 0.0)
        variances = np.full(sum_of_squares.shape, np.nan, dtype=np.float64)
        estimable = valid_counts > 1
        variances[estimable] = (
            sum_of_squares[estimable]
            / (valid_counts[estimable] - 1)
        )

        std = np.sqrt(variances)
        variable = estimable & np.isfinite(std) & (std > 1e-12)
        remove = np.flatnonzero(~variable).astype(np.int64)
        eligible = np.flatnonzero(variable).astype(np.int64)

        if self.perc_highly_var is not None:
            n_keep = max(
                1,
                int(np.floor(eligible.size * self.perc_highly_var)),
            )
            ranked = eligible[
                np.argsort(-variances[eligible], kind="stable")[:n_keep]
            ]
            select = np.sort(ranked)
        else:
            select = eligible

        if select.size == 0:
            raise ValueError("No variable features remain after preprocessing")

        self.std = std
        # After global mean imputation and sample-standard-deviation scaling,
        # each retained feature contributes (n_valid - 1) to ||A||_F^2.
        # This gives the exact denominator for PCA explained-variance ratios
        # without sharing any client-level scores.
        total_sum_squares = float(
            np.sum(valid_counts[select] - 1, dtype=np.float64)
        )
        print(
            f"Preprocessing retained {select.size}/{std.size} features "
            f"and removed {remove.size}"
        )

        #REM = self.tabdata.rows[remove]
        #SEL = self.tabdata.rows[select]
        #print(select)
        #print(SEL)
        #print(remove)
        #print(REM)
        self.out = {
            "STDS": self.std,
            "SELECT": select,
            "REMOVE": remove,
            "VARIANCES": variances,
            "TOTAL_SUM_SQUARES": np.asarray(
                [total_sum_squares],
                dtype=np.float64,
            ),
        }
        return self.out

    def compute_h_local_g(self):
        # this is the case for federated PCA and the first iteration
        # of centralised PCA
        super(AggregatorFCFederatedPCA, self).compute_h_local_g()
        self.computation_done = True
        # send data if smpc is used
        self.send_data = self.use_smpc
        return True


    # def compute_g(self, incoming):
    #     self.pca.H = incoming[COParams.H_GLOBAL.n]
    #     self.converged = incoming[COParams.CONVERGED.n]
    #     self.pca.G = np.dot(self.tabdata.scaled.T, self.pca.H)
    #     if self.federated_qr == QR.FEDERATED_QR:
    #         self.queue_qr()
    #         # send local norms
    #         if self.converged:
    #             self.queue_shutdown()
    #         else:
    #             self.step_queue = self.step_queue + [Step.COMPUTE_H_LOCAL, Step.AGGREGATE_H, Step.COMPUTE_G_LOCAL]
    #
    #     # next local step is to follow!
    #     self.computation_done = True
    #     self.send_data = False
    #     print(self.step_queue)
    #     return True
     
    def aggregate_h(self, H_list):
        '''
        This step adds up the H matrices (nr_SNPs x target dimension) matrices to
        achieve a global H matrix
        :param parameters_from_clients: The local H matrices
        :return: Global H matrix to be sent to the client
        '''

        print("Adding up H matrices from clients ...")
        #global_HI_matrix = np.zeros(H_list[0][COParams.H_LOCAL.n].shape)
        global_HI_matrix = np.zeros(H_list[0].shape)
        for m in H_list:
            global_HI_matrix += m
            #global_HI_matrix += m[COParams.H_LOCAL.n]
        print('H matrices added up')
        if getattr(self, "krylov_history", None) is not None:
            global_HI_matrix = self.krylov_history.append_product(global_HI_matrix)
        else:
            global_HI_matrix = self._canonical_qr(global_HI_matrix)

        print("///////////////////////", self.iteration_counter)
        # The previous H matrix is stored in the global variable
        if self.iteration_counter>self.n_iter:     
            #next = 'update_h_reduced'
            next_stage = "reduced"
        else:
            #next = 'update_h'
            next_stage = "iter"
        self.iteration_counter += 1
        #self.out = {COParams.H_GLOBAL.n: global_HI_matrix, COParams.CONVERGED.n: self.converged}
        
        return next_stage, global_HI_matrix

    def aggregate_h2(self, H_list):
        '''
        This step adds up the H matrices at the final stage 
        :return: Global H matrix to be sent to the client
        '''

        print("Adding up H matrices from clients ...")
        #global_HI_matrix = np.zeros(H_list[0][COParams.H_LOCAL.n].shape)
        global_H_matrix = np.zeros(H_list[0].shape)
        for m in H_list:
            global_H_matrix += m
            #global_HI_matrix += m[COParams.H_LOCAL.n]
        print('H matrices added up')
        global_H_matrix = self._canonical_qr(global_H_matrix)

        return global_H_matrix

    def compute_ritz_rotation(self, global_ritz_gram):
        """Diagonalize the projected covariance in the final H subspace."""
        gram = np.asarray(global_ritz_gram, dtype=np.float64)
        expected_shape = (self.k, self.k)
        if gram.shape != expected_shape:
            raise ValueError(
                "Expected a k-by-k Rayleigh-Ritz Gram matrix, received "
                f"{gram.shape}; expected {expected_shape}"
            )
        if not np.all(np.isfinite(gram)):
            raise ValueError("Rayleigh-Ritz Gram matrix contains non-finite values")

        # Secure aggregation and floating-point summation can introduce a tiny
        # asymmetry, so explicitly restore the mathematical symmetry first.
        gram = 0.5 * (gram + gram.T)
        eigenvalues, rotation = la.eigh(gram)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[order]
        rotation = rotation[:, order]

        scale = max(float(eigenvalues[0]), 1.0)
        rank_tolerance = (
            np.finfo(np.float64).eps
            * max(gram.shape)
            * scale
        )
        if np.any(eigenvalues <= rank_tolerance):
            raise ValueError(
                "Final projected covariance is rank deficient: "
                f"eigenvalues={eigenvalues}"
            )

        # Eigenvector signs are arbitrary. Canonical signs make repeated runs
        # and the saved PCA axes deterministic.
        pivot_rows = np.argmax(np.abs(rotation), axis=0)
        signs = np.where(
            rotation[pivot_rows, np.arange(rotation.shape[1])] < 0.0,
            -1.0,
            1.0,
        )
        rotation = rotation * signs
        singular_values = np.sqrt(eigenvalues)
        return rotation, singular_values


    def aggregate_randomized(self, reduced_list):
        global_cov = np.zeros(reduced_list[0].shape)

        for m in reduced_list:
            global_cov += m
        # unbiased
        global_cov = global_cov/(self.total_samples - 1)
        #print(self.k)
        print("my samples ................", self.total_samples)
        print('Global cov')
        data_print(global_cov)
        print("self.k:", self.k)
        print("type(self.k):", type(self.k))
        print("global_cov.shape:", global_cov.shape)
        if getattr(self, "krylov_history", None) is not None:
            from .rank_basis import leading_covariance_vectors
            return leading_covariance_vectors(global_cov, self.k)
        if not 1 <= self.k <= global_cov.shape[0]:
            raise ValueError("Reduced covariance dimension is below requested k")
        if self.k == global_cov.shape[0]:
            values, vectors = la.eigh((global_cov + global_cov.T) * 0.5)
            if values[0] <= 0:
                raise ValueError("Reduced covariance has insufficient positive eigenvalues")
            u = vectors[:, ::-1].copy()
        else:
            u, s, v = lsa.svds(global_cov, k=self.k, rng=self.random_seed)
            u = np.flip(u, axis=1)
        #self.out = {COParams.U.n: u}
        return u

    def aggregate_eigenvector_norms(self, local_eigenvector_norm_list):
        norm_squared = float(
            np.sum(
                [
                    np.asarray(value, dtype=np.float64).sum()
                    for value in local_eigenvector_norm_list
                ]
            )
        )
        if not np.isfinite(norm_squared) or norm_squared <= np.finfo(np.float64).eps:
            raise ValueError(
                "Cannot normalize a zero or non-finite distributed vector: "
                f"squared norm={norm_squared}"
            )

        eigenvector_norm = float(np.sqrt(norm_squared))
        self.out = {
            "GLOBAL_EIGENVECTOR_NORM": eigenvector_norm,
            "ORTHONORMALISATION_DONE": self.orthonormalisation_done,
        }
        self.computation_done = True
        self.send_data = True
        return (
            eigenvector_norm,
            self.orthonormalisation_done,
        )


    
    def aggregate_conorms(self, local_conorms_list):
        if not local_conorms_list:
            raise ValueError("No local Gram-Schmidt coefficients were received")

        arrays = [
            np.asarray(value, dtype=np.float64).reshape(-1)
            for value in local_conorms_list
        ]
        expected_shape = arrays[0].shape
        if any(array.shape != expected_shape for array in arrays):
            raise ValueError("Clients returned inconsistent conorm shapes")

        conorms = np.sum(arrays, axis=0)
        self.out = {"GLOBAL_CONORMS": conorms}
        self.computation_done = True
        self.send_data = True
        return conorms


    def compute_covariance(self):
        super(AggregatorFCFederatedPCA, self).compute_covariance()
        self.iteration_counter = self.iteration_counter + 1
        self.computation_done = True
        # send data if smpc is used
        self.send_data = self.use_smpc
        return True

    def pool_pc_scores(self, score_list):
        """Stack optional sample-level PC scores in client order."""
        if not score_list:
            raise ValueError("No local PC-score matrices were received")

        arrays = [
            np.asarray(scores, dtype=np.float64)
            for scores in score_list
        ]
        n_components = arrays[0].shape[1]
        if any(
            scores.ndim != 2 or scores.shape[1] != n_components
            for scores in arrays
        ):
            raise ValueError("Clients returned inconsistent PC-score shapes")

        pooled = np.concatenate(arrays, axis=0)
        self.out = {"PC_SCORES": pooled}
        return self.out

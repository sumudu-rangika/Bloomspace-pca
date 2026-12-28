from .FC_Federated_PCA import FCFederatedPCA
from .utils import get_svds_seed, data_print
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
    def __init__(self, k, n_iter):
        self.dummy = None
        self.coordinator = True
        FCFederatedPCA.__init__(self)
        
        self.n_iter = n_iter
        self.k = k
        self.total_samples = None
        self.orthonormalisation_done = False
        self.perc_highly_var = None
   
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

    def compute_means(self, local_sums):
        """Use the pooled observed count for each row, not the cohort size."""
        stats = np.sum(local_sums, axis=0, dtype=np.float64)
        if stats.ndim != 2 or stats.shape[0] != 2 or not np.isfinite(stats).all():
            raise ValueError("Expected finite per-feature sums and observed counts")
        sums, counts = stats
        # Aggregated integer counts can have small floating-point roundoff.
        observed = np.rint(counts)
        if (not np.allclose(counts, observed, atol=1e-6, rtol=0)
                or (observed < 0).any() or (observed > self.total_samples).any()):
            raise ValueError("Invalid aggregated observed counts")
        self.values_per_row = observed.astype(np.int64)
        # All-missing rows get a finite placeholder and are excluded before PCA.
        self.means = np.divide(sums, observed, out=np.zeros_like(sums), where=observed > 0)
        self.number_of_samples = self.total_samples
        self.out = {"MEANS": self.means}
        return self.out

    def compute_std(self, sum_of_sqrs, roundoff=0.0):
        ss = np.sum(sum_of_sqrs, axis=0, dtype=np.float64)
        n = self.values_per_row
        if ss.shape != n.shape or not np.isfinite(ss).all() or (ss < -roundoff).any():
            raise ValueError("Invalid aggregated sums of squared deviations")

        # A constant row can have a tiny nonzero sum of squares after rounding.
        eps = np.finfo(np.float64).eps
        floor = n * (8 * eps * np.maximum(1, np.abs(self.means))) ** 2
        variable = (n > 1) & (ss > np.maximum(floor, roundoff))
        variances = np.divide(ss, n - 1, out=np.zeros_like(ss), where=variable)
        if getattr(self, "plink_scaling", False):
            p = self.means / 2.0
            if np.any(variable & ((p <= 0) | (p >= 1))):
                raise ValueError("Invalid allele frequency for a variable feature")
            self.std = np.sqrt(np.where(variable, 2 * p * (1 - p), 0.0))
        else:
            self.std = np.sqrt(variances)

        # Preserve the existing four-decimal ranking and index tie-break.
        keep = np.flatnonzero(variable)
        order = np.lexsort((keep, -np.round(self.std[keep], 4)))
        select = keep[order]
        if self.perc_highly_var is not None:
            select = select[:int(np.floor(len(select) * self.perc_highly_var))]
        if not len(select):
            raise ValueError("No variable features with at least two observations remain")
        self.out = {"STDS": self.std, "SELECT": select,
                    "REMOVE": np.flatnonzero(~variable), "VARIANCES": variances}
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
        global_HI_matrix, R = la.qr(global_HI_matrix, mode='economic')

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
        global_H_matrix, R = la.qr(global_H_matrix, mode='economic')

        return global_H_matrix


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
        if self.k >= min(global_cov.shape):
            print('resetting k')
            self.k = min(global_cov.shape) - 1
        u, s, v = lsa.svds(global_cov, k=self.k, rng=get_svds_seed())
        u = np.flip(u, axis=1)
        #self.out = {COParams.U.n: u}
        return u

    def aggregate_eigenvector_norms(self, local_eigenvector_norm_list):
        data_print(local_eigenvector_norm_list)
        eigenvector_norm = 0
        for v in local_eigenvector_norm_list:
            eigenvector_norm = eigenvector_norm + v
        eigenvector_norm = np.sqrt(eigenvector_norm)
        # increment the vector index after sending back the norm
        #if self.current_vector >= self.k:
        #    self.orthonormalisation_done = True
        self.out = {"GLOBAL_EIGENVECTOR_NORM": eigenvector_norm, "ORTHONORMALISATION_DONE": self.orthonormalisation_done}
        self.computation_done = True
        self.send_data = True
        #return True
        return (
                eigenvector_norm,
                self.orthonormalisation_done
        )


    
    def aggregate_conorms(self, local_conorms_list):
        print('aggregating co norms')
        data_print(local_conorms_list)
        if self.use_smpc:
            #conorms = np.array(incoming[0][COParams.LOCAL_CONORMS.n])
            conorms = np.array(local_conorms_list[0], dtype=np.float64)
        else:
            conorms = np.zeros(len(local_conorms_list[0]))
            for n in local_conorms_list:
                conorms = np.sum([conorms, n], axis=0)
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

    def redistribute_projections(self, projections_list):
        #myproj = []
        #for n in projections_list:
        #    myproj.append(n)
        #myproj = np.concatenate(myproj, axis=0)
        myproj = np.concatenate(projections_list, axis=1)
        self.out = {"PROJECTIONS":myproj}
        return self.out

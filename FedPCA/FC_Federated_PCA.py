import os
import os.path as op
from .TabData import TabData
import pandas as pd
import traceback
import numpy as np
import copy
from .algo_params import QR
from .SVD import SVD
from .params import INPUT_DIR, OUTPUT_DIR
#from .COParams import COParams
import time
import scipy.linalg as la
from . import shared_functions as sh
import shutil
from sklearn.utils.extmath import svd_flip
from .utils import data_print

class FCFederatedPCA:
    def __init__(self, k=None, n_iter=None, log_transform=True):
        self.step = 0
        self.tabdata = None
        self.df = None
        self.pca = None
        self.log_transform = log_transform
        self.config_available = False
        self.out = None
        self.send_data = False
        self.computation_done = False
        self.coordinator = False
        self.step_queue = [] # this is the initial step queue
        self.state = 'waiting_for_start' # this is the inital state
        self.iteration_counter = 0
        self.converged = False
        self.outliers = []
        self.approximate_pca = True
        self.data_incoming = {}
        self.progress = 0.0
        self.silent_step=False
        self.use_smpc = False
        self.start_time = time.monotonic()
        self.n_iter = n_iter
        self.k = k

        self.means = None
        self.std = None
        self.center = True
        self.unit_variance = True

        self.client_id = None
        self.output_dir = None
        
        self.all_global_eigenvector_norms = []

        #self.input_dir = "input_dir"
        #os.makedirs(self.input_dir, exist_ok=True)
        #self.output_dir = "/Users/sumudusamarasinghe/Documents/Flwr_FedPCA/FedPCA4/FedPCA/output_dir"
        #os.makedirs(self.output_dir, exist_ok=True)

        #self.projection_file = os.path.join(self.output_dir, "projections.csv")
        #self.left_eigenvector_file = os.path.join(self.output_dir, "left_eigenvector.csv")
        #self.right_eigenvector_file = os.path.join(self.output_dir, "right_eigenvector.csv")
        #self.eigenvalue_file = os.path.join(self.output_dir, "eigenvalue.csv")
        #self.scaled_data_file = os.path.join(self.output_dir, "scaled_data.csv")
        #self.log_file = os.path.join(self.output_dir, "run.log")
        #self.explained_variance_file = os.path.join(self.output_dir, "explained_variance_file.csv")
        #self.means_file = os.path.join(self.output_dir, "means_file.csv")
        #self.stds_file = os.path.join(self.output_dir, "stds_file.csv")

        self.output_delimiter = "\t"

    def setup_client_output(self, client_id, base_output_dir: str):
         self.client_id = str(client_id)

         self.output_dir = os.path.join(base_output_dir, f"client_{self.client_id}")

         os.makedirs(self.output_dir, exist_ok=True)

         self.projection_file = os.path.join(self.output_dir, "projections.csv")
         self.left_eigenvector_file = os.path.join(self.output_dir, "left_eigenvector.csv")
         self.right_eigenvector_file = os.path.join(self.output_dir, "right_eigenvector.csv")
         self.eigenvalue_file = os.path.join(self.output_dir, "eigenvalue.csv")
         self.scaled_data_file = os.path.join(self.output_dir, "scaled_data.csv")
         self.log_file = os.path.join(self.output_dir, "run.log")
         self.explained_variance_file = os.path.join(self.output_dir, "explained_variance_file.csv")
         self.means_file = os.path.join(self.output_dir, "means_file.csv")
         self.stds_file = os.path.join(self.output_dir, "stds_file.csv") 

#    def copy_configuration(self, config):
#        print('[STARTUP] Copy configuration and create dir')
#        self.config_available = config.config_available
#        self.input_file = op.join(INPUT_DIR,config.input_dir, config.input_file)
#        os.makedirs(op.join(OUTPUT_DIR,config.output_dir), exist_ok=True)
#        self.left_eigenvector_file = op.join(OUTPUT_DIR,config.output_dir,  config.left_eigenvector_file)
#        self.right_eigenvector_file = op.join(OUTPUT_DIR,config.output_dir, config.right_eigenvector_file)
#        self.eigenvalue_file = op.join(OUTPUT_DIR,config.output_dir, config.eigenvalue_file)
#        self.projection_file = op.join(OUTPUT_DIR,config.output_dir, config.projection_file)
#        self.scaled_data_file =  op.join(OUTPUT_DIR,config.output_dir, config.scaled_data_file)
#        self.explained_variance_file = op.join(OUTPUT_DIR,config.output_dir, config.explained_variance_file)
#        self.means_file = op.join(OUTPUT_DIR,config.output_dir, 'mean.tsv')
#        self.stds_file = op.join(OUTPUT_DIR,config.output_dir, 'std.tsv')
#        self.log_file = op.join(OUTPUT_DIR,config.output_dir, 'run_log.txt')
#        self.output_delimiter = config.output_delimiter
#        self.k = config.k
#        self.exponent = config.exponent

#        self.sep = config.sep
#        self.has_rownames = config.has_rownames
#        self.has_colnames = config.has_colnames
#        self.send_projections = config.send_projections
#        self.subsample = config.subsample

#        self.center = config.center
#        self.unit_variance = config.unit_variance
#        self.highly_variable = config.highly_variable
#        self.perc_highly_var = config.perc_highly_var
#        self.log_transform = config.log_transform
#        self.max_nan_fraction = config.max_nan_fraction


    def read_input_files(self, tabdata, plink_scaling=False):
        self.progress = 0.1
        self.tabdata = tabdata
        values = np.asarray(tabdata.scaled, dtype=np.float64)
        if np.isinf(values).any():
            raise ValueError("Infinite input: use NaN for missing observations")
        if plink_scaling:
            if self.log_transform or (values < 0).any() or (values > 2).any():
                raise ValueError("PLINK scaling requires untransformed dosages in [0, 2]")
        if self.log_transform:
            if (values <= -1).any():
                raise ValueError("log2(x + 1) requires observed values greater than -1")
            values = np.log2(values + 1)
        self.tabdata.scaled = values
        self.out = {"ROW_NAMES": tabdata.rows, "SAMPLE_COUNT": tabdata.col_count}
        return self.out

    def set_data(self, df):
        self.tabdata = df

    def init_random(self):
        print('[STARTUP] Random initialisation')
        self.progress = 0.2
        self.pca = SVD.init_random(self.tabdata, k=self.k)
        self.k = self.pca.k
        #return True
        return self.pca.H

    def compute_covariance(self):
        print('[STARTUP] Computing covariance matrix')
        self.init_random()
        self.progress = 0.2
        self.covariance = np.dot(self.tabdata.scaled, self.tabdata.scaled.T)
        print('TABDATA SCALED')
        data_print(self.tabdata.scaled)
        self.k = self.pca.k
        self.out = {COParams.REDCOV.n: self.covariance}


    def set_parameters(self, incoming):
        print('[API] Setting parameters')
        self.k2 = incoming[COParams.PCS.n]*2
        self.k = incoming[COParams.PCS.n]


    def select_rows(self, incoming):
        subset = incoming[COParams.ROW_NAMES.n]
        data_print(subset)
        d = {k: v for v, k in enumerate(self.tabdata.rows)}
        index = []
        for elem in subset:
            if elem in d:
                index.append(d[elem])
        print('INDEX')
        data_print(index)
        self.tabdata.scaled = self.tabdata.scaled[index,:]
        self.tabdata.rows = self.tabdata.rows[index]
        self.tabdata.row_count = len(self.tabdata.rows)


    @staticmethod
    def _check_statistic(values, clipping_range):
        if not np.isfinite(values).all():
            raise ValueError("Non-finite preprocessing statistic")
        if clipping_range is not None:
            if not np.isfinite(clipping_range) or clipping_range <= 0:
                raise ValueError("Invalid preprocessing clipping range")
            if (np.abs(values) > clipping_range).any():
                raise ValueError("Preprocessing statistic exceeds the configured clipping range")

    def compute_sums(self, clipping_range=None):
        """Aggregate sums and observed counts together in the existing mean round."""
        x = self.tabdata.scaled
        stats = np.stack((np.nansum(x, axis=1), x.shape[1] - np.isnan(x).sum(axis=1)))
        self._check_statistic(stats, clipping_range)
        return stats

    def compute_sum_of_squares(self, global_mean, clipping_range=None):
        if global_mean.shape != (self.tabdata.scaled.shape[0],) or not np.isfinite(global_mean).all():
            raise ValueError("Invalid global mean vector")
        self.means = global_mean[:, None]
        centered = self.tabdata.scaled - self.means
        np.square(centered, out=centered)
        ss = np.nansum(centered, axis=1)
        self._check_statistic(ss, clipping_range)
        return {"SUM_OF_SQUARES": ss}

    def apply_scaling(self, incoming, highly_variable=True):
        # Subset before division. Keep all saved statistics and SNP IDs in PCA order.
        select = incoming["SELECT"]
        if not highly_variable:
            select = np.delete(np.arange(len(self.means)), incoming["REMOVE"])
        self.means = self.means[select]
        self.std = incoming["STDS"][select, None]
        self.variances = incoming["VARIANCES"][select]
        if not np.isfinite(self.std).all() or (self.std <= 0).any():
            raise ValueError("Selected features must have positive finite scales")

        x = self.tabdata.scaled[select, :]
        np.copyto(x, self.means, where=np.isnan(x))
        if self.center:
            x -= self.means
        if self.unit_variance:
            x /= self.std
        if not np.isfinite(x).all():
            raise ValueError("Non-finite values after preprocessing")
        self.tabdata.scaled = x
        self.tabdata.rows = self.tabdata.rows[select]
        self.tabdata.row_count = len(select)
        return len(select)

    def update_h(self, H_global, stage):
        #print("DEBUG self.pca:", self.pca)
        #print("DEBUG H_global shape:", H_global.shape)
        self.iteration_counter = self.iteration_counter + 1
        
        # First, update the local G estimate
        #self.pca.H = incoming[COParams.H_GLOBAL.n]
        self.pca.H = H_global
        self.pca.G = np.dot(self.tabdata.scaled.T, self.pca.H)
        self.pca.S = np.linalg.norm(self.pca.G, axis=1) #calculate norms

        if 2 <= self.iteration_counter <= self.n_iter+1:
            self.pca.H_list.append(H_global)
        if stage == "iter":
            H_local = np.dot(self.tabdata.scaled, self.pca.G)
            self.pca.H = H_local 
            return H_local
        elif stage == "reduced":
            print("MY H_LIST SIZE:..........", len(self.pca.H_list)) 
            self.init_reduced()
            return self.pca.reduced_covariance 
        else:
            raise ValueError(f"Unknown stage: {stage}")

    def save_scaled_data(self):
        saveme = pd.DataFrame(self.tabdata.scaled)
        saveme.to_csv(self.scaled_data_file, header=False, index=False, sep=str(self.output_delimiter))
        self.computation_done = True
        self.send_data = False
        return True

    def save_pca(self):
        # update PCA and save
        self.save_logs()
        if self.means is not None:
            pd.DataFrame(self.means).to_csv(self.means_file, sep=str(self.output_delimiter))
            pd.DataFrame(self.std).to_csv(self.stds_file, sep=str(self.output_delimiter))
        self.pca.to_csv(self.left_eigenvector_file, self.right_eigenvector_file, self.eigenvalue_file, sep=self.output_delimiter)

    def save_logs(self):
        with open(self.log_file, 'w') as handle:
            handle.write('iterations:\t'+str(self.iteration_counter)+'\n')
            handle.write('runtime:\t' + str(time.monotonic()-self.start_time)+'\n')
        self.out = {"FINISHED": True}

    def orthogonalise_current(self, global_conorms, current_vector):
        print('starting orthogonalise_current')
        #self.global_conorms = incoming[COParams.GLOBAL_CONORMS.n]
        self.global_conorms = global_conorms
        # update every cell individually
       
        for gp in range(len(self.global_conorms)):
            for row in range(self.pca.G.shape[0]):
                self.pca.G[row, current_vector] = self.pca.G[row, current_vector] - \
                                                      self.pca.G[row, gp] * self.global_conorms[gp]
        print('ending orthogonalise_current')


    def normalise_orthogonalised_matrix(self, global_eigenvector_norms):
        print('Normalising')
        # G = X^T H U has orthogonal columns by construction, only their norms are needed
        self.all_global_eigenvector_norms = list(global_eigenvector_norms)

        # divide all elements through the respective vector norm.
        print(self.pca.G.shape)
        print(len(self.all_global_eigenvector_norms))
        for col in range(self.pca.G.shape[1]):
            for row in range(self.pca.G.shape[0]):
                self.pca.G[row, col] = self.pca.G[row, col] / self.all_global_eigenvector_norms[col]

        # reset eigenvector norms
        # Store current eigenvalue guess
        self.pca.S = copy.deepcopy(self.all_global_eigenvector_norms)


        #self.current_vector = 1
        self.all_global_eigenvector_norms = []
        self.orthonormalisation_done = False
        self.computation_done = True
        self.send_data = False
        print('End normalising')


    def compute_projections(self):
        self.pca.projections = np.dot(self.tabdata.scaled, self.pca.G)
        print(self.pca.projections.shape)
        #if self.subsample:
        #    cov = np.cov(self.pca.projections.T)
        #    print(cov.shape)
        #    mean = np.nanmean(self.pca.projections, axis=0)
        #    print(mean.shape)
        #    fake_data = np.random.multivariate_normal(mean = mean, cov = cov, size=self.pca.projections.shape[0])
        #   print(fake_data.shape)
        #   self.out = {COParams.PROJECTIONS.n: fake_data}
        #else:
        #    self.out = {COParams.PROJECTIONS.n: self.pca.projections}

        print("scaled:", self.tabdata.scaled.shape)
        print("G:", self.pca.G.shape)
        print("projection:", self.pca.projections.shape)
        return self.pca.projections
    

    def save_projections(self, incoming=None):
        # Save local clear text projections
        self.pca.save_projections(self.projection_file, sep=str(self.output_delimiter))
        # save global sampled projections

        if incoming is not None:
            #self.pca.projections = incoming[COParams.PROJECTIONS.n]
            self.pca.projections = incoming
            self.pca.save_projections(self.projection_file+'.all', sep=str(self.output_delimiter))

    def save_explained_variance(self):
        varex = sh.variance_explained(eigenvalues=self.pca.S, variances=self.variances)
        pd.DataFrame(varex).to_csv(self.explained_variance_file, sep=str(self.output_delimiter))

    def init_federated_qr(self):
        self.orthonormalisation_done = False
        self.current_vector = 0
        self.global_cornoms = []
        self.local_vector_conorms = []
        self.local_eigenvector_norm = -1
        self.all_global_eigenvector_norms = []

    def init_power_iteration(self):
        self.iteration_counter = 0
        self.converged = False
        self.pca.H = np.dot(self.tabdata.scaled, self.pca.G)
        self.out = {COParams.H_LOCAL.n: self.pca.H}
        self.init_federated_qr()


    def calculate_local_vector_conorms(self, global_eigenvector_norm, current_vector):
        vector_conorms = []
        # The norm received in round `current_vector` belongs to column
        # current_vector - 1 (round 0 receives the norm of column 0), so store it
        # in that slot. Appending shifted every norm by one column, which divided
        # column j by the norm of column j-1 and wrote k+1 eigenvalues.
        slot = max(current_vector - 1, 0)
        self.all_global_eigenvector_norms = (
            self.all_global_eigenvector_norms[:slot] + [global_eigenvector_norm]
        )

        for cvi in range(current_vector):
            denom = self.all_global_eigenvector_norms[cvi] ** 2
            if denom == 0:
                denom = 1e-12
            vector_conorms.append(np.dot(self.pca.G[:, cvi], self.pca.G[:, current_vector]) / denom)
        self.local_vector_conorms = vector_conorms
        local_conorms = [float(a) for a in self.local_vector_conorms]
        self.out = {"LOCAL_CONORMS": local_conorms}
        return self.out

    def compute_local_eigenvector_norm(self, current_vector):
        print('starting eigenvector norms')
        # not the euclidean norm, because the square root needs to be calculated
        # at the aggregator

        self.local_eigenvector_norm = np.dot(self.pca.G[:, current_vector],
                                  self.pca.G[:, current_vector])
        print(self.k)
        #if self.current_vector >= self.k:
        #    self.orthonormalisation_done = True
        self.out = {"LOCAL_EIGENVECTOR_NORM": float(self.local_eigenvector_norm)}
        #self.out = {"LOCAL_EIGENVECTOR_NORM": float(self.local_eigenvector_norm), "ORTHONORMALISATION_DONE": self.orthonormalisation_done}
        return self.out
        
    def compute_local_eigenvector_norms(self):
        # squared norms of all columns of G; the square root is taken at the aggregator
        self.local_eigenvector_norm = np.sum(self.pca.G * self.pca.G, axis=0)
        self.out = {"LOCAL_EIGENVECTOR_NORM": self.local_eigenvector_norm}
        return self.out

    def init_reduced(self):
        """Project scaled data onto an orthonormal basis of H_list.

        Applies SVD and svd_flip so clients produce the same column signs for H
        across CPU architectures, BLAS thread counts, and Python/SciPy builds.
        """
        H_stack = np.concatenate(self.pca.H_list, axis=1)
        tempo_k = max(1, min(H_stack.shape[0], H_stack.shape[1]) - 1)
        H, _, _ = np.linalg.svd(H_stack, full_matrices=False)
        H = H[:, :tempo_k].copy()
        H, _ = svd_flip(H, None, u_based_decision=True)
        H = H.T
        self.pca.reduced = np.dot(H, self.tabdata.scaled)
        self.pca.reduced_covariance = np.dot(self.pca.reduced, self.pca.reduced.T)
        print("tempo_k:", tempo_k)
        print("H_stack.shape:", H_stack.shape[1])
        print("Length:", len(self.pca.H_list))
        print("tabdata scaled:", self.tabdata.scaled.shape)
        print("reduced:", self.pca.reduced.shape)
        print("tabdata.T:", self.pca.reduced.T.shape)
        print("red cov:", self.pca.reduced_covariance.shape)
        print("H:", H.shape)
        print("reduced.T:", self.pca.reduced.T.shape)
        return self.pca.reduced_covariance        
        
    def project_u(self, u_global):
        self.pca.G = np.dot(self.pca.reduced.T, u_global)
        self.pca.H = np.dot(self.pca.G.T, self.tabdata.scaled.T).T
        print(self.pca.G.shape)
        print(self.pca.H.shape)
        #self.out = {"H_LOCAL": self.pca.H}
        return self.pca.G
    
    def compute_g(self, u_global):
        self.k = min(self.k, u_global.shape[1])
        self.pca.H = u_global[:, 0:self.k]
        #self.pca.G = np.dot(self.tabdata.scaled.T, self.pca.H)[:, 0:self.k]
        self.pca.G = np.dot(self.pca.reduced.T, self.pca.H)[:, 0:self.k]
        print("DIM:",self.pca.G.shape)
        return self.pca.G
        
    def project_u_cov(self, incoming):
        self.pca.H = incoming[COParams.U.n]
        print('Setting k')
        self.k = self.pca.H.shape[1]
        self.pca.G = np.dot(self.tabdata.scaled.T, self.pca.H)

    def save_h(self, global_H_matrix):
        self.pca.H = global_H_matrix

    def send_h(self):
        self.pca.H = np.dot(self.tabdata.scaled, self.pca.G)
        self.out = {"H_LOCAL": self.pca.H}
        return self.out

    #def copy_input_to_output(self):
    #    print('MOVE INPUT TO OUTPUT')
    #    #shutil.copytree(INPUT_DIR, OUTPUT_DIR, dirs_exist_ok=True)
    #    shutil.copytree(self.input_dir, self.output_dir, dirs_exist_ok=True)

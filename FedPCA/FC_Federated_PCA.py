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
         if os.path.lexists(self.projection_file + ".all"):
             raise FileExistsError("Found legacy projections.csv.all; use a fresh output directory")
         self.pc_scores_file = os.path.join(self.output_dir, "pc_scores.csv")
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


    def read_input_files(self, tabdata):
        self.progress = 0.1
        self.tabdata = tabdata 
        #self.tabdata = TabData.from_file(self.input_file, header=self.has_colnames,
        #                                 index=self.has_rownames, sep=self.sep)

        if self.log_transform:
            print("Log Transform performed")
            self.tabdata.scaled = np.log2(self.tabdata.scaled + 1)
       
        nans = np.sum(np.isnan(self.tabdata.scaled), axis=1)
        infs = np.sum(np.isinf(self.tabdata.scaled), axis=1)
        isneginf = np.sum(np.isneginf(self.tabdata.scaled), axis=1)
        nans = np.sum([nans, isneginf, infs], axis=0)
        self.out = {"ROW_NAMES" : self.tabdata.rows, "SAMPLE_COUNT": self.tabdata.col_count, "NAN": nans}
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


    def compute_sums(self):
        self.sums = np.nansum(self.tabdata.scaled, axis=1)
        self.out = {"SUMS": self.sums, "SAMPLE_COUNT": self.tabdata.col_count}
        
        return (
                self.sums
                #self.tabdata.col_count
        )        

    def compute_sum_of_squares(self, global_mean):
        print("global_mean shape:", global_mean.shape)
        print("global_mean size:", global_mean.size)
        print("global_mean ndim:", global_mean.ndim)
        
        #self.means = global_mean.reshape((-1, 1))
        self.means = global_mean.reshape((len(global_mean),1))
        print(self.means.shape)
        self.sos = np.nansum(np.square(self.tabdata.scaled-self.means), axis=1)
        self.out = {"SUM_OF_SQUARES": self.sos.flatten()}
        return self.out        

    def apply_scaling(self, incoming, highly_variable=True):
        self.std = incoming["STDS"].reshape((len(incoming["STDS"]),1))
        self.variances = incoming["VARIANCES"]
        remove = incoming["REMOVE"] # remove due to 0
        select = incoming["SELECT"] # select due to highly var
        # for row in range(self.tabdata.scaled.shape[0]):
        #     self.tabdata.scaled[row, :]= self.tabdata.scaled[row, :]- self.means[row,0]
        if self.center:
            self.tabdata.scaled = np.subtract(self.tabdata.scaled,self.means)

        # self.tabdata.scaled = np.delete(self.tabdata.scaled, remove)
        # self.tabdata.rows = np.delete(self.tabdata.rows, remove)
        if self.unit_variance:
            self.tabdata.scaled = self.tabdata.scaled/self.std

        if self.center:
            # impute. After centering, the mean should be 0, so this effectively mean imputation
            self.tabdata.scaled = np.nan_to_num(self.tabdata.scaled, nan=0, posinf=0, neginf=0)
        else:
            # impute
            self.tabdata.scaled = np.where(np.isnan(self.tabdata.scaled), self.means, self.tabdata.scaled)

        #print(select)
        #print(remove)
        if highly_variable:

            self.tabdata.scaled = self.tabdata.scaled[select, :]
            self.tabdata.rows = self.tabdata.rows[select]
            print('Selected')
        return self.tabdata.scaled.shape[0]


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


    def save_local_projections(self):
        """Keep the per-feature contribution and per-sample scores on this client."""
        x, h, g = self.tabdata.scaled, self.pca.H, self.pca.G
        if (x.ndim != 2 or h.ndim != 2 or g.ndim != 2 or h.shape[1] == 0
                or h.shape[0] != x.shape[0] or g.shape != (x.shape[1], h.shape[1])):
            raise ValueError("Incompatible scaled data, SNP loading or sample vector shapes")

        # Use the final saved H, including its QR signs, not an assumed G * sigma.
        scores = x.T @ h
        self.pca.projections = x @ g  # legacy local diagnostic for compare_to_centralised.py
        if not np.isfinite(scores).all() or not np.isfinite(self.pca.projections).all():
            raise ValueError("Non-finite local projections or PC scores")

        self.pca.save_projections(self.projection_file, sep=self.output_delimiter)
        pd.DataFrame(
            scores, index=self.tabdata.columns,
            columns=[f"PC{i + 1}" for i in range(scores.shape[1])],
        ).to_csv(self.pc_scores_file, sep=self.output_delimiter)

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

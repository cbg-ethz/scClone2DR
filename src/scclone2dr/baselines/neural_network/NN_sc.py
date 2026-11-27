# scClone2DR
#
# Copyright (C) 2026 Quentin Duchemin
# Computational Biology Group, ETH Zurich (ETHZ)
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published
# by the Free Software Foundation, version 3.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# See the GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see:
# https://www.gnu.org/licenses/gpl-3.0.html

import torch
import torch.nn as nn
import torch.optim as optim
from ...inference.model_evaluator import ModelEvaluator, _GUIDE_TYPE_KEY, Results
from ...data.basedataset import BaseDataset
import pickle
from copy import deepcopy
from ...utils import *

class NN_sc_model(nn.Module):
    def __init__(self, dim_feat=1, Kmax=7, D=10):
        super().__init__()
        self.fc1 = nn.Linear(2*dim_feat, 128)  # Input size is 28x28 for MNIST dataset
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)
        self.gammas = nn.Parameter(torch.ones(Kmax, dim_feat))
        self.betas = nn.Parameter(torch.ones(D, dim_feat))
        self.D = D

    def forward(self, X, mask):
        Kmax, N, n_cells, L = X.shape
        Xsubclones = ( torch.sum(X[0,:,:,:] * (masked_softmax(torch.matmul(X[0,:,:,:], self.gammas[0,:]), mask[0,:,:], dim=1)).unsqueeze(2), dim=1) ).unsqueeze(0)
        for k in range(1, Kmax):
            Xsubclones = torch.cat( (Xsubclones, (torch.sum(X[k,:,:,:] * (masked_softmax(torch.matmul(X[k,:,:,:], self.gammas[k,:]), mask[k,:,:], dim=1)).unsqueeze(2), dim=1)).unsqueeze(0)), dim=0)   
         
        Xsubclones_perm = ( (Xsubclones.permute(1, 0, 2).unsqueeze(0)).repeat(self.D,1,1,1)).reshape(-1, L)  # from Kmax x N x dim feat to  (N x Kmax) x dim_feat
        x = torch.cat((Xsubclones_perm, ((self.betas.unsqueeze(1).unsqueeze(1)).repeat(1,N,Kmax,1)).reshape(-1, L)), dim=1)
        
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        x = torch.exp(x)
        return x


class NN_sc(BaseDataset, ModelEvaluator):
    """
    Neural Network model to estimate survival probabilities.
    This class should be used with features defined at the single-cell level.
    """
    def __init__(self, cluster2clonelabel, clonelabel2cat, use_true_proportions=False):
        BaseDataset.__init__(self)
        self.cluster2clonelabel = cluster2clonelabel
        self.clonelabel2cat = clonelabel2cat
        self._init_cat_clonelabel()        
        from ...model import scClone2DR
        self.model = scClone2DR(mode_nu="noise_correction", mode_theta="not shared decoupled")
        self.model.configure(self)
        self.use_true_proportions = use_true_proportions
        ModelEvaluator.__init__(self, self.model)
        self.results = {}


    def eval(self, data, true_params=None):
        """
        Evaluate results on test data
        """
        Kmax, N, n_cells, dim_pathways = data['X'].shape
        N = data['n_r'].shape[2]
        D = data['D']
        frac_r = 1. - data['n0_r'] / data['n_r']
        mean_frac_r = torch.sum(data['masks']['R']*torch.nan_to_num(frac_r), dim=0) / torch.sum(data['masks']['R'], dim=0)
    
        if self.use_true_proportions:
            proportions_rna = data['proportions']
        else:
            ### 2) Correcting RNA proportions using control wells
            proportions_rna = (data['n_rna'] / torch.sum(data['n_rna'], dim=0).unsqueeze(0)).T        
        proportions = torch.zeros((N,Kmax))
        for i in range(N):
            lsk =  [k for k,el in enumerate(data['masks']['C'][:,i]) if el]
            if (torch.sum(proportions_rna[i,1:])<1e-5):
                proportions[i,0] = 1
            else:
                pi0fd = 1.-torch.mean(data['frac_c'][lsk,i])
                proportions[i,0] = pi0fd
                proportions[i,1:] = (1-pi0fd) * proportions_rna[i,1:] / torch.sum(proportions_rna[i,1:])
                
    
        # Vectorize
        dim_feat = data['X'].shape[2] 
        D = data['n_r'].shape[1]
        Ndrug = data['n_r'].shape[2]
        Kmax = data['X'].shape[0]

        with torch.no_grad():
            self.model.eval()
            ratio_pis = self.model(data['X'], data['masks']['SingleCell'])
            fold_change_pred = torch.log(torch.sum( torch.reshape(ratio_pis, (D, Ndrug, Kmax)) * proportions[-Ndrug:,:].unsqueeze(0), dim=2))

        pi = deepcopy(ratio_pis)
        pi = torch.reshape(pi, (D,Ndrug,Kmax)).permute(0,2,1)
        if not(true_params is None):
            for d in range(D):
                for i in range(Ndrug):
                    pi[d,:,i] *= torch.sum(true_params['pi'][d,:,i]) / torch.sum(pi[d,:,i])


        self.r = self.compute_all(data, {'pi':pi, 'proportions':proportions}, true_params, fold_change=False)
        self.r.fold_change_pred = fold_change_pred.T

        #     self.kl_survival_probas(true_params, {'pi':pi})
        #     self.overall_survival_error(true_params, {'pi':pi, 'proportions':proportions})
        #     self.spearman_drug(true_params, data, params={'pi':pi})
        #     self.drug_effects({'pi':pi, 'proportions':proportions}, true_params=true_params)
        #     self.spearman_subclone(true_params, data, params={'pi':pi})
        # self.pi = pi
        # self.proportions = proportions
        # self.results['fold_change_pred'] = (fold_change_pred).numpy()
        # self.results['fold_change_obs'] = self.get_fold_change_obs(data)

    def train(self, data_train, nb_epochs=1000, lr=0.01, verbose=False):
        """
        Train the model
        """
        Kmax, N,  n_cells, dim_pathways = data_train['X'].shape
        N = data_train['n_r'].shape[2]
        D = data_train['D']
        frac_r = data_train['n0_r'] / data_train['n_r']
        mean_frac_r = torch.sum(data_train['masks']['R']*torch.nan_to_num(frac_r), dim=0) / torch.sum(data_train['masks']['R'], dim=0) 
        frac_c = data_train['n0_c'] / data_train['n_c']
        mean_frac_c = torch.sum(data_train['masks']['C']*torch.nan_to_num(frac_c), dim=0) / torch.sum(data_train['masks']['C'], dim=0)
        scores = mean_frac_c[:N].unsqueeze(0) / mean_frac_r # D x N

        # Look only at the pairs (drug, patient) for which we have data
        MASK_drug_patients = 1.*(torch.sum(data_train['masks']['R'], dim=0)!=0)
        scores = torch.nan_to_num(scores)

        if self.use_true_proportions:
            proportions_rna = data_train['proportions']
        else:
            ### 2) Correcting RNA proportions using control wells
            proportions_rna = (data_train['n_rna'] / torch.sum(data_train['n_rna'], dim=0).unsqueeze(0)).T
        proportions = torch.zeros((N,Kmax))
        for i in range(N):
            lsk =  [k for k,el in enumerate(data_train['masks']['C'][:,i]) if el]
            if (torch.sum(proportions_rna[i,1:])<1e-5):
                proportions[i,0] = 1
            else:
                pi0fd = 1.-torch.mean(data_train['frac_c'][lsk,i])
                proportions[i,0] = pi0fd
                proportions[i,1:] = (1-pi0fd) * proportions_rna[i,1:] / torch.sum(proportions_rna[i,1:])


        # Vectorize
        dim_feat = data_train['X'].shape[3] 
        D = data_train['n_r'].shape[1]
        Ndrug = data_train['n_r'].shape[2]
        Kmax = data_train['X'].shape[0]
        vec_proportions = proportions.unsqueeze(0)
        
        self.model = NN_sc_model(dim_feat=dim_feat, Kmax=Kmax, D=D) #, props_ini = proportions, D=D)
        loss_fn = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr, betas=(0.90, 0.999))


        for step in range(nb_epochs):
            # compute loss
            sub_scores = self.model(data_train['X'], data_train['masks']['SingleCell'])
            hat_scores = torch.sum( torch.reshape(sub_scores, (D, Ndrug, Kmax)) * vec_proportions, dim=2)
            loss = loss_fn(MASK_drug_patients*hat_scores, scores)        
            loss.backward()
            # take a step and zero the parameter gradients
            optimizer.step()
            optimizer.zero_grad()

            if (step % 2 == 0) and verbose:
                print('[iter {}]  loss: {:.4f}'.format(step, loss))

import numpy as np
import torch
import torch.nn as nn

class GMM_HMM(nn.Module):
    def __init__(self, n_states, n_mix, input_dim, covariance_type='diag'):
        """
        Initialize GMM-HMM model.
        
        Args:
            n_states (int): Number of hidden states.
            n_mix (int): Number of Gaussian mixtures per state.
            input_dim (int): Dimension of input features.
            covariance_type (str): Type of covariance matrix ('diag' supported).
        """
        super(GMM_HMM, self).__init__()
        self.n_states = n_states
        self.n_mix = n_mix
        self.input_dim = input_dim
        self.covariance_type = covariance_type

        # Initialize parameters (in log domain for probabilities)
        # Transition probabilities: A[i, j] = P(state_j | state_i)
        self.trans_log_prob = nn.Parameter(torch.randn(n_states, n_states))
        
        # Initial state probabilities: pi[i] = P(state_i at t=0)
        self.start_log_prob = nn.Parameter(torch.randn(n_states))
        
        # GMM parameters
        # Means: (n_states, n_mix, input_dim)
        self.means = nn.Parameter(torch.randn(n_states, n_mix, input_dim))
        
        # Log variances: (n_states, n_mix, input_dim) - using log var for stability and positivity constraint via exp
        self.log_vars = nn.Parameter(torch.randn(n_states, n_mix, input_dim))
        
        # Mixture weights: (n_states, n_mix)
        self.mix_log_weights = nn.Parameter(torch.randn(n_states, n_mix))

    def _normalize_params(self):
        """Helper to normalize probabilities (softmax) for valid probability distributions."""
        with torch.no_grad():
            self.trans_log_prob.data = torch.log_softmax(self.trans_log_prob, dim=1)
            self.start_log_prob.data = torch.log_softmax(self.start_log_prob, dim=0)
            self.mix_log_weights.data = torch.log_softmax(self.mix_log_weights, dim=1)

    def _compute_log_emission_probs(self, x):
        """
        Compute log emission probabilities for each state.
        
        Args:
            x (torch.Tensor): Input sequence of shape (T, input_dim).
            
        Returns:
            log_emission (torch.Tensor): Shape (T, n_states).
        """
        T, D = x.shape
        
        # Expand x to (T, 1, 1, D) for broadcasting
        x_expanded = x.view(T, 1, 1, D)
        
        # Expand means and vars to (1, n_states, n_mix, D)
        means_expanded = self.means.view(1, self.n_states, self.n_mix, D)
        vars_expanded = torch.exp(self.log_vars).view(1, self.n_states, self.n_mix, D)
        
        # Compute log Gaussian probability
        # log N(x; mu, var) = -0.5 * (log(2*pi) + log(var) + (x-mu)^2/var)
        # Sum over dimensions D
        log_2pi = np.log(2 * np.pi)
        log_prob_per_dim = -0.5 * (log_2pi + self.log_vars.view(1, self.n_states, self.n_mix, D) + 
                                   (x_expanded - means_expanded)**2 / vars_expanded)
        
        log_prob_gmm_comp = torch.sum(log_prob_per_dim, dim=-1) # (T, n_states, n_mix)
        
        # Add mixture weights
        # log P(x|state) = log sum_k (w_k * N(x|mu_k, var_k))
        #                = logsumexp_k (log w_k + log N(x|mu_k, var_k))
        mix_log_weights_expanded = torch.log_softmax(self.mix_log_weights, dim=1).view(1, self.n_states, self.n_mix)
        log_emission = torch.logsumexp(mix_log_weights_expanded + log_prob_gmm_comp, dim=2) # (T, n_states)
        
        return log_emission

    def forward_algorithm(self, x):
        """
        Compute the forward variables (alpha).
        
        Args:
            x (torch.Tensor): Input sequence (T, input_dim).
            
        Returns:
            log_alpha (torch.Tensor): Log forward probabilities (T, n_states).
        """
        T = x.shape[0]
        log_emission = self._compute_log_emission_probs(x)
        log_alpha = torch.zeros(T, self.n_states, device=x.device)
        
        # Initialization
        # alpha_0(i) = pi_i * b_i(x_0)
        log_alpha[0] = torch.log_softmax(self.start_log_prob, dim=0) + log_emission[0]
        
        # Recursion
        # alpha_t(j) = [sum_i alpha_{t-1}(i) * a_{ij}] * b_j(x_t)
        trans_log_prob = torch.log_softmax(self.trans_log_prob, dim=1)
        
        for t in range(1, T):
            # log sum_i exp(log_alpha[t-1, i] + log_trans[i, j])
            # We can use broadcasting: (n_states, 1) + (n_states, n_states) -> (n_states, n_states)
            # Then logsumexp over dim 0 (previous states)
            log_alpha_prev = log_alpha[t-1].view(self.n_states, 1)
            log_trans_score = torch.logsumexp(log_alpha_prev + trans_log_prob, dim=0)
            log_alpha[t] = log_trans_score + log_emission[t]
            
        return log_alpha

    def backward_algorithm(self, x):
        """
        Compute the backward variables (beta).
        
        Args:
            x (torch.Tensor): Input sequence (T, input_dim).
            
        Returns:
            log_beta (torch.Tensor): Log backward probabilities (T, n_states).
        """
        T = x.shape[0]
        log_emission = self._compute_log_emission_probs(x)
        log_beta = torch.zeros(T, self.n_states, device=x.device)
        
        # Initialization
        # beta_{T-1}(i) = 1 (log beta = 0)
        log_beta[T-1] = 0.0
        
        # Recursion
        # beta_t(i) = sum_j a_{ij} * b_j(x_{t+1}) * beta_{t+1}(j)
        trans_log_prob = torch.log_softmax(self.trans_log_prob, dim=1)
        
        for t in range(T-2, -1, -1):
            # log sum_j exp(log_trans[i, j] + log_emission[t+1, j] + log_beta[t+1, j])
            term = trans_log_prob + log_emission[t+1].view(1, self.n_states) + log_beta[t+1].view(1, self.n_states)
            log_beta[t] = torch.logsumexp(term, dim=1)
            
        return log_beta

    def viterbi(self, x):
        """
        Decode the most likely state sequence using the Viterbi algorithm.
        
        Args:
            x (torch.Tensor): Input sequence (T, input_dim).
            
        Returns:
            path (list): List of state indices.
            log_prob (float): Log probability of the path.
        """
        T = x.shape[0]
        log_emission = self._compute_log_emission_probs(x)
        
        # log_delta[t, i] is the max log probability of a path ending at state i at time t
        log_delta = torch.zeros(T, self.n_states, device=x.device)
        # psi[t, i] stores the best previous state for state i at time t
        psi = torch.zeros(T, self.n_states, dtype=torch.long, device=x.device)
        
        # Initialization
        log_delta[0] = torch.log_softmax(self.start_log_prob, dim=0) + log_emission[0]
        
        trans_log_prob = torch.log_softmax(self.trans_log_prob, dim=1)
        
        # Recursion
        for t in range(1, T):
            # For each state j, find max_i (delta_{t-1}(i) * a_{ij})
            # (n_states, 1) + (n_states, n_states) -> (n_states, n_states)
            prev_score = log_delta[t-1].view(self.n_states, 1) + trans_log_prob
            max_score, max_idx = torch.max(prev_score, dim=0)
            
            log_delta[t] = max_score + log_emission[t]
            psi[t] = max_idx
            
        # Termination
        log_prob, best_last_state = torch.max(log_delta[T-1], dim=0)
        
        # Backtracking
        path = [best_last_state.item()]
        for t in range(T-1, 0, -1):
            prev_state = psi[t, path[-1]].item()
            path.append(prev_state)
            
        return path[::-1], log_prob.item()

    def forward(self, x):
        """
        Forward pass for nn.Module compatibility. 
        Returns the log likelihood of the sequence.
        """
        log_alpha = self.forward_algorithm(x)
        # Log likelihood is log sum_i alpha_T(i)
        log_likelihood = torch.logsumexp(log_alpha[-1], dim=0)
        return log_likelihood
    


%% OPTIMISED DATA GENERATION — using built-in findpeaks, not PSO
%  Key optimisations:
%    1. Pre-allocate all pattern arrays instead of growing cell arrays
%    2. Vectorised temperature computation (no inner loops)
%    3. Simulink 'fast restart' to avoid recompiling the model each run
%    4. parsim() for parallel simulation (requires Parallel Computing Toolbox)
%    5. Pre-allocated numeric results matrix instead of growing cell array
%    6. Single bulk write to Excel at the end
%  Falls back gracefully if Parallel Computing Toolbox is unavailable.
clear; clc;

%% ========================================================================
%  HELPER: vectorised irradiance-to-temperature mapping
%  ========================================================================
G2T = @(G) round(15 + (G - 100) .* (45 - 15) ./ (1000 - 100));

%% ========================================================================
%  1–9. BUILD ALL PATTERNS (pre-allocated, vectorised)
%  ========================================================================

% ---- 1. UNIFORM PATTERNS ------------------------------------------------
G_vals = (300:50:1000).';
nU     = numel(G_vals);
uniform_names = cell(nU,1);
uniform_G     = cell(nU,1);
uniform_T     = cell(nU,1);
for k = 1:nU
    Gv = G_vals(k);
    Tv = round(20 + (Gv - 300) * (45 - 20) / (1000 - 300));
    uniform_names{k} = sprintf('Uniform_%d', Gv);
    uniform_G{k}     = ones(3,3) * Gv;
    uniform_T{k}     = ones(3,3) * Tv;
end
fprintf('Uniform patterns: %d\n', nU);

% ---- 2. ROW-WISE PATTERNS -----------------------------------------------
tmp_names = {}; tmp_G = {}; tmp_T = {};
cnt = 0;
for G_top = 700:50:1000
    for diff = 150:50:400
        G_rows = G_top - (0:2).' * diff;       % [3x1]
        if G_rows(3) < 100 || G_rows(1) > 1000; continue; end
        cnt = cnt + 1;
        T_rows = G2T(G_rows);
        tmp_names{cnt} = sprintf('Row_%d_%d_%d', G_rows(1), G_rows(2), G_rows(3));
        tmp_G{cnt}     = repmat(G_rows, 1, 3);  % 3x3
        tmp_T{cnt}     = repmat(T_rows, 1, 3);
    end
end
row_names = tmp_names(:); row_G = tmp_G(:); row_T = tmp_T(:);
fprintf('Row patterns: %d\n', cnt);

% ---- 3. COLUMN-WISE PATTERNS --------------------------------------------
tmp_names = {}; tmp_G = {}; tmp_T = {};
cnt = 0;
for G_left = 700:50:1000
    for diff = 150:50:400
        G_cols = G_left - (0:2) * diff;         % [1x3]
        if G_cols(3) < 100 || G_cols(1) > 1000; continue; end
        cnt = cnt + 1;
        T_cols = G2T(G_cols);
        tmp_names{cnt} = sprintf('Col_%d_%d_%d', G_cols(1), G_cols(2), G_cols(3));
        tmp_G{cnt}     = repmat(G_cols, 3, 1);  % 3x3
        tmp_T{cnt}     = repmat(T_cols, 3, 1);
    end
end
col_names = tmp_names(:); col_G = tmp_G(:); col_T = tmp_T(:);
fprintf('Col patterns: %d\n', cnt);

% ---- 4. DIAGONAL PATTERNS -----------------------------------------------
[II, JJ] = ndgrid(1:3, 1:3);  % II=row index, JJ=col index (matches original i,j)
tmp_names = {}; tmp_G = {}; tmp_T = {};
cnt = 0;
for G_top = 700:50:1000
    for diff = 100:50:300
        G_mat = G_top - (II + JJ - 2) * diff;
        if any(G_mat(:) < 100) || any(G_mat(:) > 1000); continue; end
        cnt = cnt + 1;
        tmp_names{cnt} = sprintf('Diag_%d_%d_%d', G_mat(1,1), G_mat(2,2), G_mat(3,3));
        tmp_G{cnt}     = G_mat;
        tmp_T{cnt}     = G2T(G_mat);
    end
end
diag_names = tmp_names(:); diag_G = tmp_G(:); diag_T = tmp_T(:);
fprintf('Diagonal patterns: %d\n', cnt);

% ---- 5. CORNER PATTERNS -------------------------------------------------
tmp_names = {}; tmp_G = {}; tmp_T = {};
cnt = 0;
corner_tags = {'BR','BL','TR','TL'};
for G_full = 800:50:1000
    for G_mid = 400:50:700
        for G_dark = 100:50:350
            if G_mid >= G_full || G_dark >= G_mid; continue; end
            base_mats = {
                [G_full,G_full,G_full; G_full,G_mid,G_mid;  G_full,G_mid,G_dark];
                [G_full,G_full,G_full; G_mid, G_mid,G_full; G_dark,G_mid,G_full];
                [G_full,G_mid, G_dark; G_full,G_mid,G_mid;  G_full,G_full,G_full];
                [G_dark,G_mid, G_full; G_mid, G_mid,G_full; G_full,G_full,G_full];
            };
            for c = 1:4
                G_mat = base_mats{c};
                if any(G_mat(:) < 100) || any(G_mat(:) > 1000); continue; end
                cnt = cnt + 1;
                tmp_names{cnt} = sprintf('Corner_%s_%d_%d_%d', corner_tags{c}, G_full, G_mid, G_dark);
                tmp_G{cnt}     = G_mat;
                tmp_T{cnt}     = G2T(G_mat);       % vectorised
            end
        end
    end
end
corner_names = tmp_names(:); corner_G = tmp_G(:); corner_T = tmp_T(:);
fprintf('Corner patterns: %d\n', cnt);

% ---- 6. CHECKERBOARD PATTERNS -------------------------------------------
tmp_names = {}; tmp_G = {}; tmp_T = {};
cnt = 0;
for G_high = 700:50:1000
    for G_low = 100:50:600
        if (G_high - G_low) < 200; continue; end
        checker_A = [G_high,G_low,G_high; G_low,G_high,G_low;  G_high,G_low,G_high];
        checker_B = [G_low,G_high,G_low;  G_high,G_low,G_high; G_low,G_high,G_low];
        cnt = cnt + 1;
        tmp_names{cnt} = sprintf('Checker_A_%d_%d', G_high, G_low);
        tmp_G{cnt}     = checker_A;
        tmp_T{cnt}     = G2T(checker_A);
        cnt = cnt + 1;
        tmp_names{cnt} = sprintf('Checker_B_%d_%d', G_high, G_low);
        tmp_G{cnt}     = checker_B;
        tmp_T{cnt}     = G2T(checker_B);
    end
end
checker_names = tmp_names(:); checker_G = tmp_G(:); checker_T = tmp_T(:);
fprintf('Checker patterns: %d\n', cnt);

% ---- 7. HEAVY SHADING PATTERNS ------------------------------------------
tmp_names = {}; tmp_G = {}; tmp_T = {};
cnt = 0;
for G_bright = 700:50:1000
    for G_shade = 100:50:400
        if (G_bright - G_shade) < 300; continue; end
        T_bright = G2T(G_bright);
        T_shade  = G2T(G_shade);
        G_base   = ones(3,3) * G_shade;
        T_base   = ones(3,3) * T_shade;
        for pos = 1:9
            row = ceil(pos/3);
            col = mod(pos-1,3) + 1;
            G_mat = G_base; G_mat(row,col) = G_bright;
            T_mat = T_base; T_mat(row,col) = T_bright;
            cnt = cnt + 1;
            tmp_names{cnt} = sprintf('Heavy_pos%d_%d_%d', pos, G_bright, G_shade);
            tmp_G{cnt}     = G_mat;
            tmp_T{cnt}     = T_mat;
        end
    end
end
heavy_names = tmp_names(:); heavy_G = tmp_G(:); heavy_T = tmp_T(:);
fprintf('Heavy patterns: %d\n', cnt);

% ---- 8. SINGLE ROW SHADED PATTERNS --------------------------------------
tmp_names = {}; tmp_G = {}; tmp_T = {};
cnt = 0;
row_tags = {'Top','Mid','Bot'};
for G_bright = 700:50:1000
    for G_shade = 100:50:400
        if (G_bright - G_shade) < 300; continue; end
        base_mats = {
            [G_shade,G_shade,G_shade; G_bright,G_bright,G_bright; G_bright,G_bright,G_bright];
            [G_bright,G_bright,G_bright; G_shade,G_shade,G_shade; G_bright,G_bright,G_bright];
            [G_bright,G_bright,G_bright; G_bright,G_bright,G_bright; G_shade,G_shade,G_shade];
        };
        for r = 1:3
            G_mat = base_mats{r};
            cnt = cnt + 1;
            tmp_names{cnt} = sprintf('SingleRow_%s_%d_%d', row_tags{r}, G_bright, G_shade);
            tmp_G{cnt}     = G_mat;
            tmp_T{cnt}     = G2T(G_mat);  % vectorised
        end
    end
end
srow_names = tmp_names(:); srow_G = tmp_G(:); srow_T = tmp_T(:);
fprintf('Single row patterns: %d\n', cnt);

% ---- 9. GRADIENT PATTERNS -----------------------------------------------
[II, JJ] = ndgrid(0:2, 0:2);       % II=row offset, JJ=col offset (matches original i-1, j-1)
tmp_names = {}; tmp_G = {}; tmp_T = {};
cnt = 0;
for G_topleft = 800:50:1000
    for row_drop = 150:50:350
        for col_drop = 25:25:100
            G_mat = G_topleft - II*row_drop - JJ*col_drop;
            if any(G_mat(:) < 100) || any(G_mat(:) > 1000); continue; end
            cnt = cnt + 1;
            tmp_names{cnt} = sprintf('Gradient_%d_r%d_c%d', G_topleft, row_drop, col_drop);
            tmp_G{cnt}     = G_mat;
            tmp_T{cnt}     = G2T(G_mat);
        end
    end
end
grad_names = tmp_names(:); grad_G = tmp_G(:); grad_T = tmp_T(:);
fprintf('Gradient patterns: %d\n', cnt);

%% --- COMBINE ALL PATTERNS -----------------------------------------------
all_names = [uniform_names; row_names; col_names; diag_names; ...
             corner_names; checker_names; heavy_names; srow_names; grad_names];
all_G     = [uniform_G;     row_G;     col_G;     diag_G;     ...
             corner_G;     checker_G;     heavy_G;     srow_G;     grad_G];
all_T     = [uniform_T;     row_T;     col_T;     diag_T;     ...
             corner_T;     checker_T;     heavy_T;     srow_T;     grad_T];

num_patterns = numel(all_names);
fprintf('\nTotal patterns to simulate: %d\n', num_patterns);

%% ========================================================================
%  RUN SIMULATIONS  —  parsim (parallel) with FastRestart fallback
%  ========================================================================
model_name = 'IESCON2026_PV';
load_system([model_name '.slx']);

% --- Determine whether Parallel Computing Toolbox is available -----------
has_PCT = ~isempty(ver('parallel'));

if has_PCT
    % =====================================================================
    %  PARALLEL PATH — uses parsim() to run simulations across workers
    % =====================================================================
    fprintf('\n>>> Parallel Computing Toolbox detected. Using parsim().\n');

    % Build SimulationInput array
    simIn(1:num_patterns) = Simulink.SimulationInput(model_name);
    for k = 1:num_patterns
        simIn(k) = simIn(k).setVariable('G', all_G{k});
        simIn(k) = simIn(k).setVariable('T', all_T{k});
    end

    % Run all simulations in parallel
    % 'ShowProgress' prints a progress bar
    % 'UseFastRestart' avoids recompilation overhead on each worker
    simOut = parsim(simIn, ...
        'ShowProgress',   'on', ...
        'UseFastRestart', 'on', ...
        'TransferBaseWorkspaceVariables', 'off');

    % --- Post-process results (vectorised where possible) ----------------
    % Pre-allocate numeric result matrix:  [num_patterns x 7]
    %   columns: V_mpp, I_mpp, P_max, num_peaks, Kp, Ki, Kd
    res_num = zeros(num_patterns, 7);

    for k = 1:num_patterns
        V = simOut(k).V_pv(:,2);
        I = simOut(k).I_pv(:,2);
        P = V .* I;

        [P_max, idx] = max(P);
        V_mpp = V(idx);
        I_mpp = I(idx);

        [~, locs] = findpeaks(P, 'MinPeakProminence', 0.05 * P_max);

        Kp = 1 / V_mpp;
        Ki = P_max / (V_mpp^2);
        Kd = V_mpp / (10 * P_max);

        res_num(k,:) = [round(V_mpp,4), round(I_mpp,4), round(P_max,4), ...
                        numel(locs), round(Kp,6), round(Ki,6), round(Kd,6)];
    end

else
    % =====================================================================
    %  SERIAL PATH — uses FastRestart to avoid recompilation overhead
    % =====================================================================
    fprintf('\n>>> No Parallel Computing Toolbox. Using FastRestart (serial).\n');

    % Pre-allocate
    res_num = zeros(num_patterns, 7);

    set_param(model_name, 'FastRestart', 'on');

    for k = 1:num_patterns
        if mod(k, 50) == 1
            fprintf('Running %d/%d: %s\n', k, num_patterns, all_names{k});
        end

        assignin('base', 'G', all_G{k});
        assignin('base', 'T', all_T{k});

        out = sim(model_name);
        V   = out.V_pv(:,2);
        I   = out.I_pv(:,2);
        P   = V .* I;

        [P_max, idx] = max(P);
        V_mpp = V(idx);
        I_mpp = I(idx);

        [~, locs] = findpeaks(P, 'MinPeakProminence', 0.05 * P_max);

        Kp = 1 / V_mpp;
        Ki = P_max / (V_mpp^2);
        Kd = V_mpp / (10 * P_max);

        res_num(k,:) = [round(V_mpp,4), round(I_mpp,4), round(P_max,4), ...
                        numel(locs), round(Kp,6), round(Ki,6), round(Kd,6)];
    end

    set_param(model_name, 'FastRestart', 'off');
end

%% ========================================================================
%  EXPORT TO EXCEL — bulk write (much faster than cell-by-cell)
%  ========================================================================

% Flatten G and T matrices into columns (9 each)
G_flat = zeros(num_patterns, 9);
T_flat = zeros(num_patterns, 9);
for k = 1:num_patterns
    G_flat(k,:) = all_G{k}(:).';   % column-major -> row
    T_flat(k,:) = all_T{k}(:).';
end

% Re-order from column-major to row-major: (1,1),(1,2),(1,3),(2,1),...
%   MATLAB's (:) gives column-major: (1,1),(2,1),(3,1),(1,2),...
%   We need row-major order to match original headers
col_order = [1 4 7 2 5 8 3 6 9];   % maps col-major index -> row-major
G_flat = G_flat(:, col_order);
T_flat = T_flat(:, col_order);

data_table = table(all_names, ...
    G_flat(:,1), G_flat(:,2), G_flat(:,3), ...
    G_flat(:,4), G_flat(:,5), G_flat(:,6), ...
    G_flat(:,7), G_flat(:,8), G_flat(:,9), ...
    T_flat(:,1), T_flat(:,2), T_flat(:,3), ...
    T_flat(:,4), T_flat(:,5), T_flat(:,6), ...
    T_flat(:,7), T_flat(:,8), T_flat(:,9), ...
    res_num(:,1), res_num(:,2), res_num(:,3), res_num(:,4), ...
    res_num(:,5), res_num(:,6), res_num(:,7), ...
    'VariableNames', {'Pattern', ...
        'G_1_1','G_1_2','G_1_3', ...
        'G_2_1','G_2_2','G_2_3', ...
        'G_3_1','G_3_2','G_3_3', ...
        'T_1_1','T_1_2','T_1_3', ...
        'T_2_1','T_2_2','T_2_3', ...
        'T_3_1','T_3_2','T_3_3', ...
        'V_mpp_V','I_mpp_A','P_max_W','Num_peaks', ...
        'Kp','Ki','Kd'});

writetable(data_table, 'PV_GMPP_Results_SunPower_SPR305.xlsx');
fprintf('\nDone. Results saved to PV_GMPP_Results_SunPower_SPR305.xlsx\n');
fprintf('Total rows: %d\n', num_patterns);

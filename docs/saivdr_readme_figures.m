%SAIVDR_README_FIGURES Generate the figures of README.md
%
% This script runs quickstart.m and saves the figures used in README.md
% to docs/images. Run it from any folder:
%
%    >> run('<path to SaivDr>/docs/saivdr_readme_figures.m')
%
% Requirements: MATLAB R2025a
%
% Copyright (c) 2026, Shogo MURAMATSU
%
% All rights reserved.
%
% Contact address: Shogo MURAMATSU,
%    Faculty of Engineering, Niigata University,
%    8050 2-no-cho Ikarashi, Nishi-ku,
%    Niigata, 950-2181, JAPAN
%
% https://www.eng.niigata-u.ac.jp/~msiplab/
%
rootdir_ = fileparts(fileparts(mfilename('fullpath')));
imgdir_ = fullfile(rootdir_,'docs','images');
if ~exist(imgdir_,'dir')
    mkdir(imgdir_)
end
olddir_ = cd(rootdir_);
cleanup_ = onCleanup(@() cd(olddir_));
run(fullfile(rootdir_,'quickstart.m'))

%% Restoration: original, observed, ISTA with NSOLT and Wiener filter
hfig = figure('Color','w','Position',[100 100 1200 360]);
tl = tiledlayout(hfig,1,4,'TileSpacing','compact','Padding','compact');
imgs = {orgImg, obsImg, resImg, wnfImg};
ttls = {'Original', ...
    sprintf('Observed (blur + noise)\nPSNR: %.2f dB',psnr(obsImg,orgImg)), ...
    sprintf('ISTA with NSOLT\nPSNR: %.2f dB',psnr_ista), ...
    sprintf('Wiener filter\nPSNR: %.2f dB',psnr_wfdc)};
for iImg = 1:numel(imgs)
    nexttile(tl)
    imshow(imgs{iImg})
    title(ttls{iImg},'FontWeight','normal')
end
exportgraphics(hfig,fullfile(imgdir_,'restoration.png'),'Resolution',100)

%% Atomic images of the NSOLT
hfig1.Color = 'w';
exportgraphics(hfig1,fullfile(imgdir_,'atoms.png'),'Resolution',100)

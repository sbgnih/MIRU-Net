% Run this script after placing the inference MAT files in results/.
base = fileparts(mfilename('fullpath'));
load(fullfile(base,'reference','range_grid.mat'),'dZ');
names = ["Wrench","Plane","Tower","Wire stripper"];
refs = ["banshou","plane","tower","boxianqian"];
files = ["banshou48","plane","tower2","lockingpliers"];
scores = nan(4,6);
used = false(4,1);
for k=1:4
    file = fullfile(base,'results',files(k)+".mat");
    if ~isfile(file), continue; end
    data = load(file,'enhanced_img');
    ref = load(fullfile(base,'reference',refs(k)+"_real_new.mat"),'SAR_Image');
    assert(isfield(data,'enhanced_img') && numel(data.enhanced_img)==81*81,'Expected enhanced_img with 6561 entries in %s',file);
    img = squeeze(data.enhanced_img);
    if isvector(img), img=reshape(img,81,81).'; end
    assert(isequal(size(img),[81 81]),'Expected an 81 x 81 image.');
    pred = unit(img.');
    % Project the new BP reference over positive ranges only.
    truth = unit(max(abs(double(ref.SAR_Image(:,:,dZ(:,k)>0))),[],3).');
    mse = immse(pred,truth);
    scores(k,:) = [mse,1000*mse,psnr(pred,truth,1), ...
        ssim(pred,truth,'DynamicRange',1),entropy(pred),std2(pred)];
    used(k)=true;
end
assert(any(used),'No named MAT files in results/. See README.txt.');
metrics = array2table(scores(used,:),'VariableNames', ...
    {'MSE','MSE_x1000','PSNR_dB','SSIM','IE','IC'});
metrics = addvars(metrics,names(used).','Before',1,'NewVariableNames','Target');
disp(metrics);
writetable(metrics,fullfile(base,'metrics_2D.csv'));
function out=unit(in)
    out=abs(double(in));
    peak=max(out(:));
    assert(all(isfinite(out(:))) && peak>0,'Invalid input magnitude.');
    out=out/peak;
end


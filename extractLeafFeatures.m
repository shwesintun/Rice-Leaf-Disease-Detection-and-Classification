function leafFeatures = extractLeafFeatures(rgbImg)
%rgbImg is input rgb image
grayImg = rgb2gray(rgbImg);

% extract features
glcms = graycomatrix(grayImg);
stats = graycoprops(glcms,'Contrast Correlation Energy Homogeneity');
Contrast = stats.Contrast;
%Correlation = stats.Conrrelation;
Energy = stats.Energy;
Homogeneity = stats.Homogeneity;
Mean = mean2(rgbImg);
Standard_Deviation = std2(rgbImg);
Entropy = entropy(rgbImg);
RMS = mean2(rms(rgbImg));
%Skewness = skewness(img)
Variance = mean2(var(double(rgbImg)));
a = sum(double(rgbImg(:)));
Smoothness = 1-(1/(1+a));
% Inverse Difference Movement
m = size(rgbImg,1);
n = size(rgbImg,2);
in_diff = 0;
for i = 1:m
    for j = 1:n
        temp = rgbImg(i,j)./(1+(i-j).^2);
         in_diff = in_diff+temp;
    end
end
IDM = double(in_diff);
leafFeatures = [Contrast,Energy,Homogeneity,...
    Mean, Standard_Deviation, Entropy, RMS,...
    Variance, Smoothness, IDM];

end


trainFolder = 'D:/LeafClassificationSystem/PaddyImages/TrainData/';
testFolder = 'D:/LeafClassificationSystem/PaddyImages/TestData/';

imdsTrain = imageDatastore(trainFolder, 'LabelSource', 'foldername', 'IncludeSubfolders', true);
imdsTest = imageDatastore(testFolder, 'LabelSource', 'foldername', 'IncludeSubfolders', true);

disp('Load imds of images folder . . .');

noTrainImages = length(imdsTrain.Files);
noTestImages = length(imdsTest.Files);

disp('Train images =');
disp(noTrainImages);
disp('Test images =');
disp(noTestImages);

disp('Get All labels . . .');
trainLabels = imdsTrain.Labels;
testLabels = imdsTest.Labels;

%  Training feature Extraction 

trainFeatures = zeros(noTrainImages, 10);

for i=1:noTrainImages
    img = imread(string(imdsTrain.Files(i)));
    img = imresize(img, [600,800]);
%     grayLeaf = rgb2gray(img);
    %Apply pre-processing steps
    [bwImg, rgbImg]= generateLeafMask(img);
    disp('leaf mask generating . . .');
    trainFeatures(i,:) = extractLeafFeatures(rgbImg);
    disp('training feature extration . . .');
    disp(i);
end
% trainFeatures = trainFeatures.';

testFeatures = zeros(noTestImages, 10);

for i=1:noTestImages
    img = imread(string(imdsTest.Files(i)));
    img = imresize(img, [600,800]);
%     grayLeaf = rgb2gray(img);
    %Apply pre-processing steps
    [bwImg, rgbImg]= generateLeafMask(img);
    disp('leaf mask generating . . .');
    testFeatures(i,:) = extractLeafFeatures(rgbImg);
    disp('testing feature extration . . .');
    disp(i);
end

% training 
classifier = fitcecoc(trainFeatures, trainLabels,...
    'Learners', 'Linear', 'Coding', 'onevsall');

predictedLabels = predict(classifier, testFeatures);

confMat = confusionmat(testLabels, predictedLabels);

plotconfusion(testLabels,predictedLabels);


% confMat = bsxfun(@rdivide, confMat, sum(confMat,2));
acc = 100*sum(diag(confMat))/sum(confMat(:));
% accuracy = mean(predictedLabels == testingLabels)
%disp(acc);
fprintf('\n Classification Accuracy : %g %% \n ',acc);




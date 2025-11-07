
%Paddy Leaf Diseases Detection and Classification System

imgFolder = 'D:/LeafClassificationSystem/LeafDataset/';

imds = imageDatastore(imgFolder, 'LabelSource', 'foldername', 'IncludeSubfolders', true);

disp('Load imds of images folder . . .');

noImages = length(imds.Files);
disp('Total images =');
disp(noImages);

disp('Get All labels . . .');
label = imds.Labels;

% feature Extraction 

leafFeatures = [];

for i=1:noImages
    img = imread(string(imds.Files(i)));
    img = imresize(img, [600,800]);
    %grayLeaf = rgb2gray(img);
    %Apply pre-processing steps
    [bwImg, rgbImg]= generateLeafMask(img);
    disp('leaf mask generating . . .');
    leafFeatures(i,:) = extractLeafFeatures(rgbImg);
    disp('feature extration . . .');
    disp(i);
end
leafFeatures = leafFeatures.';

% Start cross validation 
rng('default'); 
% Divide data into k-folds
kfold = 10;
fold=cvpartition(label,'kfold',kfold);
% Pre
Afold=zeros(kfold,1); confmat=0;

% Start deep learning
for i=1:kfold
  % Call index of training & testing sets
  trainIdx=fold.training(i); testIdx=fold.test(i);
  
  % Call training & testing features and labels
  disp(i);
  xtrain=leafFeatures(:,trainIdx); ytrain=label(trainIdx);
  xtest=leafFeatures(:,testIdx); ytest=label(testIdx);
  
  % Convert label of both training and testing into categorial format
  ytrain=categorical(ytrain); ytest=categorical(ytest);
  
  % Training model
  classifier = fitcecoc(xtrain, ytrain,...
    'Learners', 'Linear', 'Coding', 'onevsall', 'ObservationsIn', 'column');

  % Perform testing
  Pred = predict(classifier, xtest, 'ObservationsIn', 'column');
  
   
  % Confusion matrix
  con=confusionmat(ytest,Pred);
  
  % Store temporary
  confmat=confmat+con; 
  
  % Accuracy of each k-fold
  Afold(i,1)=100*sum(diag(con))/sum(con(:));
  fprintf('\n Fold: %g %% \n ', i);
  fprintf('\n Classification Accuracy: %g %% \n ',Afold(i,1));
end

cm = plotconfusion(ytest,Pred);

% Average accuracy over k-folds 
Acc=mean(Afold); 
% Store result
CNN.fold=Afold; CNN.acc=Acc; CNN.con=confmat; 
fprintf('\n Classification Accuracy : %g %% \n ',Acc);




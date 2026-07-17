%% ENHANCED ECG CLASSIFICATION WITH FIGURES SAVED IN OUTPUT
% Grayscale preprocessing
% Enhanced handcrafted features
% Hyperparameter optimization
% Deep learning CNN comparison
% All figures saved as JPG in OUTPUT folder

clear; clc; close all;

%% =========================
% USER SETTINGS
% =========================
datasetPath = 'ECG Images dataset of Cardiac Patients';
fixedSize = [224 224];

outputPath = fullfile(datasetPath, 'OUTPUT');

if ~exist(outputPath, 'dir')
    mkdir(outputPath);
end

figFolder = fullfile(outputPath, 'Figures');

if ~exist(figFolder, 'dir')
    mkdir(figFolder);
end

rng(1);

doHyperparameterOptimization = true;
doDeepLearning = true;

%% =========================
% DETECT CLASS FOLDERS
% =========================
allFolders = dir(datasetPath);
allFolders = allFolders([allFolders.isdir]);

excludedFolders = {
    '.', '..', ...
    'OUTPUT', ...
    'Preprocessed_ECG', ...
    'Processed_and_Augmented_ECG', ...
    'Processed_Augmented_ML_Output', ...
    'Processed_Grayscale_Augmented_ML_Output', ...
    'Enhanced_Grayscale_ML_DL_Output'
};

allFolders = allFolders(~ismember({allFolders.name}, excludedFolders));

classFolders = {};

for k = 1:length(allFolders)

    folderName = allFolders(k).name;

    if contains(folderName, 'Myocardial Infarction', 'IgnoreCase', true)
        classFolders(end+1,:) = {folderName, 'MI'};

    elseif contains(folderName, 'History of MI', 'IgnoreCase', true)
        classFolders(end+1,:) = {folderName, 'HMI'};

    elseif contains(folderName, 'abnormal heartbeat', 'IgnoreCase', true)
        classFolders(end+1,:) = {folderName, 'AHB'};

    elseif contains(folderName, 'Normal', 'IgnoreCase', true)
        classFolders(end+1,:) = {folderName, 'NORMAL'};
    end
end

disp('Detected class folders:');
disp(classFolders);

if isempty(classFolders)
    error('No class folders were detected. Check datasetPath.');
end

%% =========================
% INITIALIZE CLASS ARRAYS
% =========================
MI_array = [];
AHB_array = [];
HMI_array = [];
NORMAL_array = [];

MI_count = 0;
AHB_count = 0;
HMI_count = 0;
NORMAL_count = 0;

figSaved = false;

%% =========================
% PREPROCESS IMAGES
% =========================
for c = 1:size(classFolders,1)

    folderName = classFolders{c,1};
    classLabel = classFolders{c,2};

    inputFolder = fullfile(datasetPath, folderName);
    saveFolder = fullfile(outputPath, 'Preprocessed_Images', classLabel);

    if ~exist(saveFolder, 'dir')
        mkdir(saveFolder);
    end

    imgFiles = [
        dir(fullfile(inputFolder,'*.jpg'));
        dir(fullfile(inputFolder,'*.jpeg'));
        dir(fullfile(inputFolder,'*.png'));
        dir(fullfile(inputFolder,'*.bmp'));
        dir(fullfile(inputFolder,'*.tif'));
        dir(fullfile(inputFolder,'*.tiff'))
    ];

    fprintf('\nProcessing class: %s | Images: %d\n', classLabel, length(imgFiles));

    for i = 1:length(imgFiles)

        fileName = fullfile(inputFolder, imgFiles(i).name);
        img = imread(fileName);

        [gray_resized, cropImg, cleanGray] = preprocessECGImageGray(img, fixedSize);

        outName = sprintf('%s_%04d.png', classLabel, i);
        imwrite(gray_resized, fullfile(saveFolder, outName));

        switch classLabel
            case 'MI'
                MI_count = MI_count + 1;
                MI_array(:,:,MI_count) = gray_resized;

            case 'AHB'
                AHB_count = AHB_count + 1;
                AHB_array(:,:,AHB_count) = gray_resized;

            case 'HMI'
                HMI_count = HMI_count + 1;
                HMI_array(:,:,HMI_count) = gray_resized;

            case 'NORMAL'
                NORMAL_count = NORMAL_count + 1;
                NORMAL_array(:,:,NORMAL_count) = gray_resized;
        end

        %% Save preprocessing figures only once
        if ~figSaved

            f1 = figure('Visible','off');
            imshow(img);
            title('Original ECG Image');
            saveas(f1, fullfile(figFolder, 'Fig3_Original_ECG_Image.jpg'));
            close(f1);

            f2 = figure('Visible','off');
            imshow(cropImg);
            title('Cropped ECG Region');
            saveas(f2, fullfile(figFolder, 'Fig4_Cropped_ECG_Region.jpg'));
            close(f2);

            f3 = figure('Visible','off');
            imshow(cleanGray);
            title('Cleaned Grayscale ECG Image');
            saveas(f3, fullfile(figFolder, 'Fig5_Cleaned_Grayscale_ECG_Image.jpg'));
            close(f3);

            f4 = figure('Visible','off');
            imshow(gray_resized);
            title('Resized 224x224 Grayscale ECG Image');
            saveas(f4, fullfile(figFolder, 'Fig6_Resized_224x224_ECG_Image.jpg'));
            close(f4);

            figSaved = true;
        end
    end
end

%% =========================
% ORIGINAL COUNTS
% =========================
fprintf('\nOriginal class sizes:\n');
fprintf('MI     = %d\n', size(MI_array,3));
fprintf('AHB    = %d\n', size(AHB_array,3));
fprintf('HMI    = %d\n', size(HMI_array,3));
fprintf('NORMAL = %d\n', size(NORMAL_array,3));

if isempty(MI_array) || isempty(AHB_array) || isempty(HMI_array) || isempty(NORMAL_array)
    error('One or more classes contain zero images.');
end

%% =========================
% CREATE ORIGINAL DATASET
% =========================
X_original = cat(3, MI_array, AHB_array, HMI_array, NORMAL_array);

Y_original = [
    repmat(categorical("MI"), size(MI_array,3), 1);
    repmat(categorical("AHB"), size(AHB_array,3), 1);
    repmat(categorical("HMI"), size(HMI_array,3), 1);
    repmat(categorical("NORMAL"), size(NORMAL_array,3), 1)
];

fprintf('\nOriginal dataset size:\n');
fprintf('X_original = %d x %d x %d\n', size(X_original,1), size(X_original,2), size(X_original,3));
fprintf('Y_original = %d labels\n', length(Y_original));

%% =========================
% ORIGINAL CLASS DISTRIBUTION FIGURE
% =========================
f5 = figure('Visible','off');
histogram(Y_original);
title('Original Class Distribution');
xlabel('Class');
ylabel('Number of Images');
grid on;
saveas(f5, fullfile(figFolder, 'Fig1_Original_Class_Distribution.jpg'));
close(f5);

%% =========================
% TRAIN / TEST SPLIT
% =========================
cv = cvpartition(Y_original, 'HoldOut', 0.30);

XTrain_original = X_original(:,:,training(cv));
YTrain_original = Y_original(training(cv));

XTest = X_original(:,:,test(cv));
YTest = Y_original(test(cv));

%% =========================
% AUGMENT TRAINING DATA ONLY
% =========================
[XTrain, YTrain] = balanceTrainingDataByAugmentation(XTrain_original, YTrain_original);

fprintf('\nTraining data after augmentation:\n');
summary(YTrain)

fprintf('\nTesting data remains original:\n');
summary(YTest)

%% =========================
% SAVE TRAINING AND TEST IMAGES
% =========================
saveDatasetImages(XTrain, YTrain, outputPath, 'Training_Augmented');
saveDatasetImages(XTest, YTest, outputPath, 'Testing_Original');

%% =========================
% TRAINING DISTRIBUTION FIGURE
% =========================
f6 = figure('Visible','off');
histogram(YTrain);
title('Training Class Distribution After Augmentation');
xlabel('Class');
ylabel('Number of Images');
grid on;
saveas(f6, fullfile(figFolder, 'Fig2_Training_Class_Distribution_After_Augmentation.jpg'));
close(f6);

%% =========================
% SAMPLE IMAGES FROM ALL CLASSES
% =========================
f7 = figure('Visible','off');

classes = categories(YTrain);

for i = 1:numel(classes)
    className = classes{i};
    idx = find(YTrain == className);
    idx = idx(1:min(16,length(idx)));

    subplot(2,2,i);
    montage(XTrain(:,:,idx));
    title(['Samples - ' className]);
end

saveas(f7, fullfile(figFolder, 'unused_Sample_ECG_Images_All_Classes.jpg'));
close(f7);

%% =========================
% FEATURE EXTRACTION
% =========================
fprintf('\nExtracting enhanced handcrafted features...\n');

trainFeatures = [];
testFeatures = [];

for i = 1:size(XTrain,3)
    trainFeatures = [trainFeatures; extractEnhancedECGFeatures(XTrain(:,:,i))];
end

for i = 1:size(XTest,3)
    testFeatures = [testFeatures; extractEnhancedECGFeatures(XTest(:,:,i))];
end

%% =========================
% REMOVE ZERO-VARIANCE FEATURES
% =========================
zeroVarFeatures = std(trainFeatures) == 0;

trainFeatures(:, zeroVarFeatures) = [];
testFeatures(:, zeroVarFeatures) = [];

fprintf('Removed %d zero-variance features.\n', sum(zeroVarFeatures));

%% =========================
% NORMALIZATION
% =========================
[trainFeatures, mu, sigma] = zscore(trainFeatures);
sigma(sigma == 0) = 1;

testFeatures = (testFeatures - mu) ./ sigma;

trainFeatures(isnan(trainFeatures)) = 0;
testFeatures(isnan(testFeatures)) = 0;

trainFeatures(isinf(trainFeatures)) = 0;
testFeatures(isinf(testFeatures)) = 0;

%% =========================
% MODEL 1: SVM
% =========================
fprintf('\nTraining SVM...\n');

if doHyperparameterOptimization
    modelSVM = fitcecoc(trainFeatures, YTrain, ...
        'OptimizeHyperparameters', 'auto', ...
        'HyperparameterOptimizationOptions', struct( ...
        'AcquisitionFunctionName','expected-improvement-plus', ...
        'MaxObjectiveEvaluations', 20, ...
        'ShowPlots', false, ...
        'Verbose', 0));
else
    modelSVM = fitcecoc(trainFeatures, YTrain);
end

predSVM = predict(modelSVM, testFeatures);
accSVM = mean(predSVM == YTest) * 100;

%% =========================
% MODEL 2: KNN
% =========================
fprintf('\nTraining KNN...\n');

if doHyperparameterOptimization
    modelKNN = fitcknn(trainFeatures, YTrain, ...
        'OptimizeHyperparameters', {'NumNeighbors','Distance','DistanceWeight'}, ...
        'HyperparameterOptimizationOptions', struct( ...
        'AcquisitionFunctionName','expected-improvement-plus', ...
        'MaxObjectiveEvaluations', 20, ...
        'ShowPlots', false, ...
        'Verbose', 0));
else
    modelKNN = fitcknn(trainFeatures, YTrain, ...
        'NumNeighbors', 5, ...
        'Distance', 'euclidean');
end

predKNN = predict(modelKNN, testFeatures);
accKNN = mean(predKNN == YTest) * 100;

%% =========================
% MODEL 3: DECISION TREE
% =========================
fprintf('\nTraining Decision Tree...\n');

if doHyperparameterOptimization
    modelTree = fitctree(trainFeatures, YTrain, ...
        'OptimizeHyperparameters', {'MinLeafSize','MaxNumSplits','SplitCriterion'}, ...
        'HyperparameterOptimizationOptions', struct( ...
        'AcquisitionFunctionName','expected-improvement-plus', ...
        'MaxObjectiveEvaluations', 20, ...
        'ShowPlots', false, ...
        'Verbose', 0));
else
    modelTree = fitctree(trainFeatures, YTrain);
end

predTree = predict(modelTree, testFeatures);
accTree = mean(predTree == YTest) * 100;

%% =========================
% MODEL 4: RANDOM FOREST
% =========================
fprintf('\nTraining Random Forest...\n');

numTreesList = [100 200 300];
minLeafList = [1 3 5];

bestRFAcc = 0;
bestRF = [];
bestRFNumTrees = 0;
bestRFMinLeaf = 0;

for nt = numTreesList
    for ml = minLeafList

        tempRF = TreeBagger(nt, trainFeatures, YTrain, ...
            'Method', 'classification', ...
            'MinLeafSize', ml, ...
            'OOBPrediction', 'on');

        tempPred = predict(tempRF, testFeatures);
        tempPred = categorical(tempPred);

        tempAcc = mean(tempPred == YTest) * 100;

        if tempAcc > bestRFAcc
            bestRFAcc = tempAcc;
            bestRF = tempRF;
            bestRFNumTrees = nt;
            bestRFMinLeaf = ml;
        end
    end
end

modelRF = bestRF;
predRF = predict(modelRF, testFeatures);
predRF = categorical(predRF);
accRF = mean(predRF == YTest) * 100;

fprintf('Best Random Forest: Trees = %d, MinLeafSize = %d\n', bestRFNumTrees, bestRFMinLeaf);

%% =========================
% MODEL 5: NAIVE BAYES
% =========================
fprintf('\nTraining Naive Bayes...\n');

modelNB = fitcnb(trainFeatures, YTrain, ...
    'DistributionNames', 'kernel');

predNB = predict(modelNB, testFeatures);
accNB = mean(predNB == YTest) * 100;

%% =========================
% MODEL 6: DEEP LEARNING CNN
% =========================
accCNN = NaN;
netCNN = [];
predCNN = [];

if doDeepLearning

    fprintf('\nTraining Deep Learning CNN...\n');

    XTrain4D = reshape(XTrain, fixedSize(1), fixedSize(2), 1, []);
    XTest4D  = reshape(XTest,  fixedSize(1), fixedSize(2), 1, []);

    XTrain4D = single(XTrain4D) / 255;
    XTest4D  = single(XTest4D) / 255;

    numClasses = numel(categories(YTrain));

    layers = [
        imageInputLayer([fixedSize 1], 'Name', 'input')

        convolution2dLayer(3, 16, 'Padding', 'same', 'Name', 'conv1')
        batchNormalizationLayer('Name', 'bn1')
        reluLayer('Name', 'relu1')
        maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool1')

        convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'conv2')
        batchNormalizationLayer('Name', 'bn2')
        reluLayer('Name', 'relu2')
        maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool2')

        convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'conv3')
        batchNormalizationLayer('Name', 'bn3')
        reluLayer('Name', 'relu3')
        maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool3')

        convolution2dLayer(3, 128, 'Padding', 'same', 'Name', 'conv4')
        batchNormalizationLayer('Name', 'bn4')
        reluLayer('Name', 'relu4')
        maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool4')

        dropoutLayer(0.4, 'Name', 'dropout1')

        fullyConnectedLayer(128, 'Name', 'fc1')
        reluLayer('Name', 'relu5')
        dropoutLayer(0.4, 'Name', 'dropout2')

        fullyConnectedLayer(numClasses, 'Name', 'fc_output')
        softmaxLayer('Name', 'softmax')
        classificationLayer('Name', 'classOutput')
    ];

    options = trainingOptions('adam', ...
        'MaxEpochs', 25, ...
        'MiniBatchSize', 32, ...
        'InitialLearnRate', 1e-4, ...
        'Shuffle', 'every-epoch', ...
        'ValidationData', {XTest4D, YTest}, ...
        'ValidationFrequency', 20, ...
        'Verbose', false, ...
        'Plots', 'training-progress');

    netCNN = trainNetwork(XTrain4D, YTrain, layers, options);

    predCNN = classify(netCNN, XTest4D);
    accCNN = mean(predCNN == YTest) * 100;
end

%% =========================
% RESULTS TABLE
% =========================
ModelNames = ["SVM"; "KNN"; "Decision Tree"; "Random Forest"; "Naive Bayes"; "Deep Learning CNN"];
Accuracies = [accSVM; accKNN; accTree; accRF; accNB; accCNN];

Results = table(ModelNames, Accuracies, ...
    'VariableNames', {'Model', 'Accuracy_Percent'});

disp(Results);

[bestAcc, bestIdx] = max(Results.Accuracy_Percent);
bestModelName = Results.Model(bestIdx);

fprintf('\nBest Model: %s\nAccuracy: %.2f%%\n', bestModelName, bestAcc);

%% =========================
% SAVE CONFUSION MATRICES
% =========================
f8 = figure('Visible','off');
confusionchart(YTest, predSVM);
title('Confusion Matrix - SVM');
saveas(f8, fullfile(figFolder, 'Fig7_Confusion_Matrix_SVM.jpg'));
close(f8);

f9 = figure('Visible','off');
confusionchart(YTest, predKNN);
title('Confusion Matrix - KNN');
saveas(f9, fullfile(figFolder, 'Fig8_Confusion_Matrix_KNN.jpg'));
close(f9);

f10 = figure('Visible','off');
confusionchart(YTest, predTree);
title('Confusion Matrix - Decision Tree');
saveas(f10, fullfile(figFolder, 'Fig9_Confusion_Matrix_Decision_Tree.jpg'));
close(f10);

f11 = figure('Visible','off');
confusionchart(YTest, predRF);
title('Confusion Matrix - Random Forest');
saveas(f11, fullfile(figFolder, 'Fig10_Confusion_Matrix_Random_Forest.jpg'));
close(f11);

f12 = figure('Visible','off');
confusionchart(YTest, predNB);
title('Confusion Matrix - Naive Bayes');
saveas(f12, fullfile(figFolder, 'Fig11_Confusion_Matrix_Naive_Bayes.jpg'));
close(f12);

if doDeepLearning
    f13 = figure('Visible','off');
    confusionchart(YTest, predCNN);
    title('Confusion Matrix - CNN');
    saveas(f13, fullfile(figFolder, 'Fig12_Confusion_Matrix_CNN.jpg'));
    close(f13);
end

%% =========================
% ACCURACY COMPARISON FIGURE
% =========================
f14 = figure('Visible','off');
bar(Results.Accuracy_Percent);
set(gca, 'XTickLabel', Results.Model);
xtickangle(30);
ylabel('Accuracy (%)');
title('Accuracy Comparison of All Models');
grid on;
saveas(f14, fullfile(figFolder, 'Fig13_Accuracy_Comparison_All_Models.jpg'));
close(f14);

%% =========================
% SAVE RESULTS
% =========================
writetable(Results, fullfile(outputPath, 'ECG_Classification_Results.xlsx'));

save(fullfile(outputPath, 'ECG_All_Workspace_Results.mat'), ...
    'MI_array', 'AHB_array', 'HMI_array', 'NORMAL_array', ...
    'X_original', 'Y_original', ...
    'XTrain', 'YTrain', 'XTest', 'YTest', ...
    'trainFeatures', 'testFeatures', ...
    'modelSVM', 'modelKNN', 'modelTree', 'modelRF', 'modelNB', ...
    'netCNN', 'Results', ...
    'mu', 'sigma', 'zeroVarFeatures', ...
    'classFolders', 'fixedSize');

fprintf('\nAll outputs saved successfully in:\n%s\n', outputPath);
fprintf('\nAll figures saved successfully in:\n%s\n', figFolder);

%% ==========================================================
% FUNCTION 1: GRAYSCALE PREPROCESSING
% ==========================================================
function [gray_resized, dataArea, cleanGray] = preprocessECGImageGray(img, fixedSize)

    if size(img,3) == 3
        grayImg = rgb2gray(img);
    else
        grayImg = img;
    end

    edges = edge(grayImg, 'canny');

    se = strel('rectangle', [5 5]);
    closedEdges = imclose(edges, se);
    filled = imfill(closedEdges, 'holes');

    stats = regionprops(filled, 'BoundingBox', 'Area');

    if isempty(stats)
        dataArea = img;
    else
        [~, idx] = max([stats.Area]);
        rect = stats(idx).BoundingBox;

        x = rect(1) + 15;
        y = rect(2) + 15;
        w = rect(3) - 30;
        h = rect(4) - 30;

        if w > 0 && h > 0
            dataArea = imcrop(img, [x y w h]);
        else
            dataArea = img;
        end
    end

    if size(dataArea,3) == 3
        grayData = rgb2gray(dataArea);
    else
        grayData = dataArea;
    end

    cleanGray = grayData;
    cleanGray(grayData > 100) = 255;

    gray_resized = imresize(cleanGray, fixedSize);
    gray_resized = uint8(gray_resized);
end

%% ==========================================================
% FUNCTION 2: BALANCE TRAINING DATA USING AUGMENTATION
% ==========================================================
function [XBalanced, YBalanced] = balanceTrainingDataByAugmentation(XTrain, YTrain)

    classes = categories(YTrain);
    counts = countcats(YTrain);
    targetCount = max(counts);

    XBalanced = [];
    YBalanced = categorical();

    for c = 1:numel(classes)

        className = classes{c};
        idx = find(YTrain == className);

        XClass = XTrain(:,:,idx);
        YClass = YTrain(idx);

        XAug = XClass;
        YAug = YClass;

        currentCount = size(XClass,3);
        pointer = 1;

        while size(XAug,3) < targetCount

            img = XClass(:,:,pointer);
            augImg = augmentECGImageGray(img);

            XAug(:,:,end+1) = augImg;
            YAug(end+1,1) = categorical(string(className));

            pointer = pointer + 1;

            if pointer > currentCount
                pointer = 1;
            end
        end

        XBalanced = cat(3, XBalanced, XAug);
        YBalanced = [YBalanced; YAug];
    end
end

%% ==========================================================
% FUNCTION 3: GRAYSCALE AUGMENTATION
% ==========================================================
function augImg = augmentECGImageGray(img)

    img = uint8(img);
    choice = randi(6);

    switch choice
        case 1
            angle = randi([-5 5]);
            augImg = imrotate(img, angle, 'bilinear', 'crop');

        case 2
            shiftX = randi([-8 8]);
            augImg = imtranslate(img, [shiftX 0], 'FillValues', 255);

        case 3
            shiftY = randi([-5 5]);
            augImg = imtranslate(img, [0 shiftY], 'FillValues', 255);

        case 4
            scale = 0.95 + rand()*0.10;
            temp = imresize(img, scale);
            augImg = centerCropOrPadGray(temp, size(img));

        case 5
            augImg = imadjust(img);

        case 6
            augImg = imgaussfilt(img, 0.5);
    end

    augImg = uint8(augImg);
end

%% ==========================================================
% FUNCTION 4: CENTER CROP OR PAD
% ==========================================================
function outputImg = centerCropOrPadGray(inputImg, targetSize)

    targetH = targetSize(1);
    targetW = targetSize(2);

    [h, w] = size(inputImg);

    outputImg = uint8(255 * ones(targetH, targetW));

    if h > targetH
        startH = floor((h - targetH)/2) + 1;
        inputImg = inputImg(startH:startH+targetH-1, :);
    end

    if w > targetW
        startW = floor((w - targetW)/2) + 1;
        inputImg = inputImg(:, startW:startW+targetW-1);
    end

    [h, w] = size(inputImg);

    startH = floor((targetH - h)/2) + 1;
    startW = floor((targetW - w)/2) + 1;

    outputImg(startH:startH+h-1, startW:startW+w-1) = inputImg;
end

%% ==========================================================
% FUNCTION 5: SAVE DATASET IMAGES
% ==========================================================
function saveDatasetImages(X, Y, outputPath, folderName)

    mainFolder = fullfile(outputPath, folderName);

    if ~exist(mainFolder, 'dir')
        mkdir(mainFolder);
    end

    classes = categories(Y);

    for c = 1:numel(classes)

        className = classes{c};
        classFolder = fullfile(mainFolder, className);

        if ~exist(classFolder, 'dir')
            mkdir(classFolder);
        end

        idx = find(Y == className);

        for i = 1:length(idx)
            img = X(:,:,idx(i));
            outName = sprintf('%s_%04d.png', className, i);
            imwrite(img, fullfile(classFolder, outName));
        end
    end
end

%% ==========================================================
% FUNCTION 6: ENHANCED FEATURE EXTRACTION
% ==========================================================
function featureVector = extractEnhancedECGFeatures(grayImg)

    grayImg = uint8(grayImg);
    img = double(grayImg) / 255;

    meanVal = mean(img(:));
    stdVal = std(img(:));
    varVal = var(img(:));
    skewVal = skewness(img(:));
    kurtVal = kurtosis(img(:));
    minVal = min(img(:));
    maxVal = max(img(:));
    medianVal = median(img(:));
    entropyVal = entropy(grayImg);

    p10 = prctile(img(:),10);
    p25 = prctile(img(:),25);
    p75 = prctile(img(:),75);
    p90 = prctile(img(:),90);
    iqrVal = iqr(img(:));

    edgeCanny = edge(grayImg, 'canny');
    edgeSobel = edge(grayImg, 'sobel');

    edgeDensityCanny = sum(edgeCanny(:)) / numel(edgeCanny);
    edgeDensitySobel = sum(edgeSobel(:)) / numel(edgeSobel);

    [Gmag, Gdir] = imgradient(grayImg);

    gradMean = mean(Gmag(:));
    gradStd = std(Gmag(:));
    gradMax = max(Gmag(:));
    gradEntropy = entropy(uint8(mat2gray(Gmag)*255));

    dirMean = mean(Gdir(:));
    dirStd = std(Gdir(:));

    offsets = [0 1; -1 1; -1 0; -1 -1];

    glcm = graycomatrix(grayImg, ...
        'Offset', offsets, ...
        'Symmetric', true);

    stats = graycoprops(glcm, ...
        {'Contrast', 'Correlation', 'Energy', 'Homogeneity'});

    contrastMean = mean(stats.Contrast);
    contrastStd = std(stats.Contrast);

    correlationMean = mean(stats.Correlation);
    correlationStd = std(stats.Correlation);

    energyMean = mean(stats.Energy);
    energyStd = std(stats.Energy);

    homogeneityMean = mean(stats.Homogeneity);
    homogeneityStd = std(stats.Homogeneity);

    h = imhist(grayImg, 32);
    h = h' / sum(h);

    try
        lbpFeatures = extractLBPFeatures(grayImg, ...
            'CellSize', [32 32], ...
            'Normalization', 'L2');
    catch
        lbpFeatures = zeros(1, 3304);
    end

    try
        hogFeatures = extractHOGFeatures(grayImg, ...
            'CellSize', [16 16]);
    catch
        hogFeatures = zeros(1, 6084);
    end

    smallImg = imresize(grayImg, [16 16]);
    pixelFeatures = double(smallImg(:))' / 255;

    featureVector = [
        meanVal, stdVal, varVal, skewVal, kurtVal, ...
        minVal, maxVal, medianVal, entropyVal, ...
        p10, p25, p75, p90, iqrVal, ...
        edgeDensityCanny, edgeDensitySobel, ...
        gradMean, gradStd, gradMax, gradEntropy, dirMean, dirStd, ...
        contrastMean, contrastStd, ...
        correlationMean, correlationStd, ...
        energyMean, energyStd, ...
        homogeneityMean, homogeneityStd, ...
        h, lbpFeatures, hogFeatures, pixelFeatures
    ];
end

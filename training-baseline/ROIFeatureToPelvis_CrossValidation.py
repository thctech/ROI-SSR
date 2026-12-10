#******************************************************* SUPPORTING BUFFERS
from SupportingBuffers import *

from sklearn.decomposition import PCA;
from sklearn.preprocessing import StandardScaler;
from sklearn.multioutput import MultiOutputRegressor;
from sklearn.linear_model import RidgeCV;

#******************************************************* SUPPORTING FUNCTIONS
def readFeatureSelectionStrategies(filePath):
    strategies = {}
    with open(filePath, "r") as f:
        lineIdx = 0
        for line in f:
            lineStr = line.strip()
            if not lineStr:
                continue
            values = [int(x.strip()) for x in lineStr.split(",") if x.strip()]
            strategies[lineIdx] = values
            lineIdx += 1
    return strategies

#******************************************************* MAIN PROCESSING FUNCTIONS
#************************* COMMON CROSS-VALIDATION SUPPORTS
def crossValidation_trainTestSplits():
    # Initialize
    print("Initializing ...");

    # Reading subject IDs
    print("Reading subject IDs ...");
    subjectIDs = sp.readListOfStrings(subjectIDFilePath);
    if (len(subjectIDs) == 0): 
        print("\t Cannot read subject ids."); exit();

    # Generate training, validating, testing ids
    print("Generating training, validating, testing ids ...");
    numOfFolds = 10; total = len(subjectIDs);
    for fold in range(numOfFolds):
        # Shuffle for each fold
        np.random.shuffle(subjectIDs);

        # Compute sizes
        trainSize = int(0.70 * total);
        validSize = int(0.15 * total);

        # Slice into train/valid/test
        trainIDs = subjectIDs[:trainSize];
        validIDs = subjectIDs[trainSize:trainSize + validSize];
        testIDs  = subjectIDs[trainSize + validSize:];

        # Save train valid and test ids to files
        sp.saveStringListToFile(trainTestSplitFolder + f"/TrainIDs_Fold_{fold}.txt", trainIDs);
        sp.saveStringListToFile(trainTestSplitFolder + f"/ValidIDs_Fold_{fold}.txt", validIDs);
        sp.saveStringListToFile(trainTestSplitFolder + f"/TestIDs_Fold_{fold}.txt", testIDs);    

    # Finished processing
    print("Finished processing.");

#************************* GLOBAL BASED WITH STATISTICAL SHAPE REGRESSION
def crossValidation_globalBased_SSR_featureToFullStructure():
    # Initializing
    print("crossValidation_globalBased_featureToFullStructure");
    if (len(sys.argv) < 7):
        print("\t Please inptut the command: [ProgramName] [StartFeatureIndex] [EndFeatureIndex] [StartNumComps] [EndNumComps] [StartValidIndex] [EndValidIndex]");
        exit();
    startFeatureIndex = int(sys.argv[1]); endFeatureIndex = int(sys.argv[2]);
    startNumComps = int(sys.argv[3]); endNumComps = int(sys.argv[4]);
    startValidIndex = int(sys.argv[5]); endValidIndex = int(sys.argv[6]);
    outFolder = globalBasedCrossValidationFolder + "/StatisticalShapeRegression/ValidationErrors";

    # Reading template information
    print("Reading template information ...");
    tempPelvicBoneMuscle = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMuscles.ply");
    allPelvicFeatures = sp.readPointsFromPPFile(templatePelvicBoneMuscleFolder + "/FeatureSelectionProtocol/AllFeaturePoints.pp");
    featureSelectionStrategyDict = readFeatureSelectionStrategies(templatePelvicBoneMuscleFolder + "/FeatureSelectionProtocol/FeatureSelectionIndexStrategies.txt");

    # Iterate for each feature selection strategy
    print("Iterate for each feature selection strategy ...");
    for featSelIndex in range(startFeatureIndex, endFeatureIndex + 1):
        # Debugging
        print("/********************************************** FEATURE SELECTION STRATEGY: ", featSelIndex);

        # Get the feature selection strategies
        print("\t Getting the feature selection strategy ...");
        featureSelectionIndices = list(featureSelectionStrategyDict.values())[featSelIndex];
        tempPelvicFeatures = allPelvicFeatures[featureSelectionIndices];
        pelvicFeatureBaryCoords, pelvicFeatureBaryIndices = sp.computeBarycentricCoordinates(tempPelvicBoneMuscle, tempPelvicFeatures);

        # Conduct training validating throughout each time of cross-validation
        for validIndex in range(startValidIndex, endValidIndex + 1):
            # Debugging information
            print("/********************************************** VALIDATION: ", validIndex);

            # Reading training and validating subject IDs
            print("Reading training and validating subject IDs ...");
            trainIDs = sp.readListOfStrings(trainTestSplitFolder + f"/TrainIDs_Fold_{validIndex}.txt");
            validIDs = sp.readListOfStrings(trainTestSplitFolder + f"/ValidIDs_Fold_{validIndex}.txt");
            numOfTrains = len(trainIDs); numOfValids = len(validIDs);

            # Forming the training and validating data
            print("Forming the training and validating data ...");
            boneMuscleTrainData = []; boneMuscleValidData = [];
            featureTrainData = []; featureValidData = [];
            print("\t Reading the training sets ...");
            for i, ID in enumerate(trainIDs):
                sp.printProgressBar(i, numOfTrains - 1);
                pelvicBoneMuscle = sp.readMesh(normalizedStructureFolder + f"/{ID}-NormalizedPelvicBoneMuscle.ply");
                pelvicFeatures = sp.reconstructPointsFromBaryCentric(pelvicBoneMuscle, pelvicFeatureBaryCoords, pelvicFeatureBaryIndices);
                featureTrainData.append(pelvicFeatures.reshape(-1));
                boneMuscleTrainData.append(pelvicBoneMuscle.vertices.reshape(-1));
            print("\t Reading the validating sets ...");
            for i, ID in enumerate(validIDs):
                sp.printProgressBar(i, numOfValids - 1);
                pelvicBoneMuscle = sp.readMesh(normalizedStructureFolder + f"/{ID}-NormalizedPelvicBoneMuscle.ply");
                pelvicFeatures = sp.reconstructPointsFromBaryCentric(pelvicBoneMuscle, pelvicFeatureBaryCoords, pelvicFeatureBaryIndices);
                featureValidData.append(pelvicFeatures.reshape(-1));
                boneMuscleValidData.append(pelvicBoneMuscle.vertices.reshape(-1));
            boneMuscleTrainData = np.array(boneMuscleTrainData);
            boneMuscleValidData = np.array(boneMuscleValidData);
            featureTrainData = np.array(featureTrainData);
            featureValidData = np.array(featureValidData);

            # Begin to train for each number of components
            print("Begin to train in each number of components ...");
            for numComps in range(startNumComps, endNumComps + 1):
                print("/***************************** FEATURE SELECTION INDEX: ", featSelIndex, ", VALIDATION INDEX: ", validIndex, ", NUM COMPS: ", numComps);

                # Scale the pelvic feature and vertex data
                print("Scaling data ...");                
                featureScaler = StandardScaler().fit(featureTrainData);
                boneMuscleScaler = StandardScaler().fit(boneMuscleTrainData);
                featureNormTrainData = featureScaler.transform(featureTrainData);
                boneMuscleNormTrainData = boneMuscleScaler.transform(boneMuscleTrainData);                

                # Control the number of components
                print("Controlling the number of components ...");
                targetNumComps = numComps;
                featureDims = featureNormTrainData.shape[1];
                boneMuscleDims = boneMuscleNormTrainData.shape[1];
                featureNumComps = min(featureDims, targetNumComps);
                boneMuscleNumComps = min(boneMuscleDims, targetNumComps);

                # Parameterize the scaled pelvic vertex and feature data
                print("Parameterization training ...");
                featurePCA = PCA(n_components=featureNumComps);                
                boneMusclePCA = PCA(n_components=boneMuscleNumComps);
                featurePCA.fit(featureNormTrainData);
                boneMusclePCA.fit(boneMuscleNormTrainData);
                featureParamTrainData = featurePCA.transform(featureNormTrainData);
                boneMuscleParamTrainData = boneMusclePCA.transform(boneMuscleNormTrainData);

                # Normalize the parameters of the features and bone muscle
                print("Normalizing the parametesr of the features and bone muscle ...");
                featureParamScaler = StandardScaler(); boneMuscleParamScaler = StandardScaler();
                featureNormParamTrainData = featureParamScaler.fit_transform(featureParamTrainData);
                boneMuscleNormParamTrainData = boneMuscleParamScaler.fit_transform(boneMuscleParamTrainData);

                # Linear regression from feature parameters to vertex parameters
                print("Regression training ...");
                featureToBoneMuscleRegressor = MultiOutputRegressor(RidgeCV(alphas=np.logspace(-6, 6, 13), cv=5, scoring='neg_mean_squared_error'));
                featureToBoneMuscleRegressor.fit(featureNormParamTrainData, boneMuscleNormParamTrainData);

                # Computing errors on the validating data
                print("Computing valiation errors ...");
                ## Scale and parameterize the validation data
                featureNormValidData = featureScaler.transform(featureValidData);
                featureParamValidData = featurePCA.transform(featureNormValidData);
                featureNormParamValidData = featureParamScaler.transform(featureParamValidData);
                ## Try to predict the pelvic vertex params from the pelvic feature params
                boneMuscleNormParamPredData = featureToBoneMuscleRegressor.predict(featureNormParamValidData);
                ## Inverse transform to the scaled Y data
                boneMuscleParamPredData = boneMuscleParamScaler.inverse_transform(boneMuscleNormParamPredData);
                boneMuscleNormPredData = boneMusclePCA.inverse_transform(boneMuscleParamPredData);
                boneMusclePredData = boneMuscleScaler.inverse_transform(boneMuscleNormPredData);
                ## Computing validating errors
                validatingErrors = [];
                for v, boneMusclePred in enumerate(boneMusclePredData):
                    boneMuscleValid = boneMuscleValidData[v];
                    boneMuscleValidVertices = boneMuscleValid.reshape(-1, 3);
                    boneMusclePredVertices = boneMusclePred.reshape(-1, 3);
                    boneMuscleNearestValidVertices = sp.estimateNearestPointsFromPoints(boneMusclePredVertices, boneMuscleValidVertices);
                    normDistances = np.linalg.norm(boneMusclePredVertices - boneMuscleNearestValidVertices, axis=1);
                    meanDistance = np.mean(normDistances);
                    validatingErrors.append(meanDistance);
                validatingErrors = np.array(validatingErrors);

                # Save the computed errors
                print("Save the computed errors ...");
                sp.saveCompressedArray(sp.pathJoin(outFolder, f"ValidatingErrors_{featSelIndex}_{validIndex}_{numComps}.npz"), validatingErrors);

    # Finished processing
    print("Finished.");

#************************* GLOBAL BASED WITH DEEP NEURAL NETOWRK REGRESSION

#************************* ROI BASED WITH STATISTICAL SHAPE REGRESSION
def crossValidation_roiBased_ROISSR_featureToPelvicBoneMuscle():
    # Initializing
    print("crossValidation_roiBased_ROISSR_featureToPelvicBoneMuscle");
    if (len(sys.argv) < 7):
        print("\t Please inptut the command: [ProgramName] [StartFeatureIndex] [EndFeatureIndex] [StartNumComps] [EndNumComps] [StartValidIndex] [EndValidIndex]");
        exit();
    startFeatureIndex = int(sys.argv[1]); endFeatureIndex = int(sys.argv[2]);
    startNumComps = int(sys.argv[3]); endNumComps = int(sys.argv[4]);
    startValidIndex = int(sys.argv[5]); endValidIndex = int(sys.argv[6]);
    outFolder = roiBasedCrossValidationFolder + "/StatisticalShapeRegression/ValidationErrors";

    # Reading template information
    print("Reading template information ...");
    allPelvicFeatures = sp.readPointsFromPPFile(templatePelvicBoneMuscleFolder + "/FeatureSelectionProtocol/AllFeaturePoints.pp");
    featureSelectionStrategyDict = readFeatureSelectionStrategies(templatePelvicBoneMuscleFolder + "/FeatureSelectionProtocol/FeatureSelectionIndexStrategies.txt");
    tempPelvicBoneMuscle = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMuscles.ply");
    tempPelvicMuscle = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisMuscles.ply");
    tempPelvicBone = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMesh.ply");
    tempWithoutJointPelvicBone = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMeshWithOutJoints.ply");
    tempLeftIliumBone = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMesh_LeftIlium.ply");
    tempRightIliumBone = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMesh_RightIlium.ply");
    tempSacrumBone = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMesh_Sacrum.ply");
    tempLeftSacroiliacJoint = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMesh_LeftSacroiliacJoint.ply");
    tempRightSacroiliacJoint = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMesh_RightSacroiliacJoint.ply");
    tempPubicJoint = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMesh_PubicJoint.ply");

    muscleVerIndices = sp.estimateNearestIndicesKDTreeBased(tempPelvicMuscle.vertices, tempPelvicBoneMuscle.vertices);
    boneVerIndices = sp.estimateNearestIndicesKDTreeBased(tempPelvicBone.vertices, tempPelvicBoneMuscle.vertices);
    withoutJointBoneVerIndices = sp.estimateNearestIndicesKDTreeBased(tempWithoutJointPelvicBone.vertices, tempPelvicBoneMuscle.vertices);
    leftIliumBoneVerIndices = sp.estimateNearestIndicesKDTreeBased(tempLeftIliumBone.vertices, tempPelvicBoneMuscle.vertices);
    rightIliumBoneVerIndices = sp.estimateNearestIndicesKDTreeBased(tempRightIliumBone.vertices, tempPelvicBoneMuscle.vertices);
    sacrumBoneVerIndices = sp.estimateNearestIndicesKDTreeBased(tempSacrumBone.vertices, tempPelvicBoneMuscle.vertices);
    leftSacroiliacJointVerIndices = sp.estimateNearestIndicesKDTreeBased(tempLeftSacroiliacJoint.vertices, tempPelvicBoneMuscle.vertices);
    rightSacroiliacJointVerIndices = sp.estimateNearestIndicesKDTreeBased(tempRightSacroiliacJoint.vertices, tempPelvicBoneMuscle.vertices);
    pubicJointVerIndices = sp.estimateNearestIndicesKDTreeBased(tempPubicJoint.vertices, tempPelvicBoneMuscle.vertices);

    # Iterate for each feature selection strategy
    print("Iterate for each feature selection strategy ...");
    for featSelIndex in range(startFeatureIndex, endFeatureIndex + 1):
        # Debugging
        print("/********************************************** FEATURE SELECTION STRATEGY: ", featSelIndex);

        # Get the feature selection strategies
        print("\t Getting the feature selection strategy ...");
        featureSelectionIndices = list(featureSelectionStrategyDict.values())[featSelIndex];
        tempPelvicFeatures = allPelvicFeatures[featureSelectionIndices];
        pelvicFeatureBaryCoords, pelvicFeatureBaryIndices = sp.computeBarycentricCoordinates(tempPelvicBoneMuscle, tempPelvicFeatures);

        # Conduct training validating throughout each time of cross-validation
        for validIndex in range(startValidIndex, endValidIndex + 1):
            # Debugging information
            print("/********************************************** VALIDATION: ", validIndex);

            # Reading training and validating subject IDs
            print("\t Reading training and validating subject IDs ...");
            trainIDs = sp.readListOfStrings(trainTestSplitFolder + f"/TrainIDs_Fold_{validIndex}.txt");
            validIDs = sp.readListOfStrings(trainTestSplitFolder + f"/ValidIDs_Fold_{validIndex}.txt");
            numOfTrains = len(trainIDs); numOfValids = len(validIDs);

            # Forming the training and validating data
            print("\t Forming the training and validating data ...");
            featureTrainData = []; featureValidData = [];
            muscleTrainData = [];
            boneTrainData = [];
            withoutJointBoneTrainData = [];
            leftIliumBoneTrainData = [];
            rightIliumBoneTrainData = [];
            sacrumBoneTrainData = [];
            leftSacroiliacJointTrainData = [];
            rightSacroiliaJointTrainData = [];
            pubicJointTrainData = [];
            boneMuscleValidData = [];
            for i, ID in enumerate(trainIDs):
                boneMuscle = sp.readMesh(normalizedStructureFolder + f"/{ID}-NormalizedPelvicBoneMuscle.ply");
                pelvicFeatures = sp.reconstructPointsFromBaryCentric(boneMuscle, pelvicFeatureBaryCoords, pelvicFeatureBaryIndices);
                muscleVertices = boneMuscle.vertices[muscleVerIndices];
                boneVertices = boneMuscle.vertices[boneVerIndices];
                withoutJointBoneVertices = boneMuscle.vertices[withoutJointBoneVerIndices];
                leftIliumBoneVertices = boneMuscle.vertices[leftIliumBoneVerIndices];
                rightIliumBoneVertices = boneMuscle.vertices[rightIliumBoneVerIndices];
                sacrumBoneVertices = boneMuscle.vertices[sacrumBoneVerIndices];
                leftSacroiliacJointVertices = boneMuscle.vertices[leftSacroiliacJointVerIndices];
                rightSacroiliaJointVertices = boneMuscle.vertices[rightSacroiliacJointVerIndices];
                pubicJointVertices = boneMuscle.vertices[pubicJointVerIndices];
                featureTrainData.append(pelvicFeatures.reshape(-1));
                muscleTrainData.append(muscleVertices.reshape(-1));
                boneTrainData.append(boneVertices.reshape(-1));
                withoutJointBoneTrainData.append(withoutJointBoneVertices.reshape(-1));
                leftIliumBoneTrainData.append(leftIliumBoneVertices.reshape(-1));
                rightIliumBoneTrainData.append(rightIliumBoneVertices.reshape(-1));
                sacrumBoneTrainData.append(sacrumBoneVertices.reshape(-1));
                leftSacroiliacJointTrainData.append(leftSacroiliacJointVertices.reshape(-1));
                rightSacroiliaJointTrainData.append(rightSacroiliaJointVertices.reshape(-1));
                pubicJointTrainData.append(pubicJointVertices.reshape(-1));
            for i, ID in enumerate(validIDs):
                boneMuscle = sp.readMesh(normalizedStructureFolder + f"/{ID}-NormalizedPelvicBoneMuscle.ply");
                pelvicFeatures = sp.reconstructPointsFromBaryCentric(boneMuscle, pelvicFeatureBaryCoords, pelvicFeatureBaryIndices);
                featureValidData.append(pelvicFeatures.reshape(-1));
                boneMuscleValidData.append(boneMuscle.vertices.reshape(-1));
            featureTrainData = np.array(featureTrainData); featureValidData = np.array(featureValidData);
            muscleTrainData = np.array(muscleTrainData);
            boneTrainData = np.array(boneTrainData);
            withoutJointBoneTrainData = np.array(withoutJointBoneTrainData);
            leftIliumBoneTrainData = np.array(leftIliumBoneTrainData);
            rightIliumBoneTrainData = np.array(rightIliumBoneTrainData);
            sacrumBoneTrainData = np.array(sacrumBoneTrainData);
            leftSacroiliacJointTrainData = np.array(leftSacroiliacJointTrainData);
            rightSacroiliaJointTrainData = np.array(rightSacroiliaJointTrainData);
            pubicJointTrainData = np.array(pubicJointTrainData);
            boneMuscleValidData = np.array(boneMuscleValidData);
            
            # Begin to train for each number of components
            print("Begin to train in each number of components ...");
            for numComps in range(startNumComps, endNumComps + 1):
                print("/***************************** FEATURE SELECTION INDEX: ", featSelIndex, ", VALIDATION INDEX: ", validIndex, ", NUM COMPS: ", numComps);

                #************************************ Define the scaling, shape and regression model
                print("Defininng the sacling, shape, and regression models ...");
                featureScaler = StandardScaler();
                muscleScaler = StandardScaler();
                boneScaler = StandardScaler();
                withoutJointBoneScaler = StandardScaler();
                leftIliumBoneScaler = StandardScaler();
                rightIliumBoneScaler = StandardScaler();
                sacrumBoneScaler = StandardScaler();
                leftSacroiliacJointScaler = StandardScaler();
                rightSacroiliacJointScaler = StandardScaler();
                pubicJointScaler = StandardScaler();
                
                featurePCA = PCA();
                musclePCA = PCA();
                bonePCA = PCA();
                withoutJointBonePCA = PCA();
                leftIliumBonePCA = PCA();
                rightIliumBonePCA = PCA();
                sacrumBonePCA = PCA();
                leftSacroiliacJointPCA = PCA();
                rightSacroiliacJointPCA = PCA();
                pubicJointPCA = PCA();

                featureParamScaler = StandardScaler();
                muscleParamScaler = StandardScaler();
                boneParamScaler = StandardScaler();
                withoutJointBoneParamScaler = StandardScaler();
                leftIliumBoneParamScaler = StandardScaler();
                rightIliumBoneParamScaler = StandardScaler();
                sacrumBoneParamScaler = StandardScaler();
                leftSacroiliacJointParamScaler = StandardScaler();
                rightSacroiliacJointParamScaler = StandardScaler();
                pubicJointParamScaler = StandardScaler();

                featureToMuscleRegressor = MultiOutputRegressor(RidgeCV(alphas=np.logspace(-6, 6, 13), cv=5, scoring='neg_mean_squared_error'));
                featureToBoneRegressor = MultiOutputRegressor(RidgeCV(alphas=np.logspace(-6, 6, 13), cv=5, scoring='neg_mean_squared_error'));
                featureToWithoutJointBoneRegressor = MultiOutputRegressor(RidgeCV(alphas=np.logspace(-6, 6, 13), cv=5, scoring='neg_mean_squared_error'));
                featureToLeftIliumBoneRegressor = MultiOutputRegressor(RidgeCV(alphas=np.logspace(-6, 6, 13), cv=5, scoring='neg_mean_squared_error'));
                featureToRightIliumBoneRegressor = MultiOutputRegressor(RidgeCV(alphas=np.logspace(-6, 6, 13), cv=5, scoring='neg_mean_squared_error'));
                featureToSacrumBoneRegressor = MultiOutputRegressor(RidgeCV(alphas=np.logspace(-6, 6, 13), cv=5, scoring='neg_mean_squared_error'));
                featureToLeftSacroiliacJointRegressor = MultiOutputRegressor(RidgeCV(alphas=np.logspace(-6, 6, 13), cv=5, scoring='neg_mean_squared_error'));
                featureToRightSacroiliacJointRegressor = MultiOutputRegressor(RidgeCV(alphas=np.logspace(-6, 6, 13), cv=5, scoring='neg_mean_squared_error'));
                featureToPubicJointRegressor = MultiOutputRegressor(RidgeCV(alphas=np.logspace(-6, 6, 13), cv=5, scoring='neg_mean_squared_error'));

                #************************************ Feature to muscle training & prediction
                print("#************************************ Feature to muscle training & prediction")
                # Training
                print("Training ...");
                featureNormTrainData = featureScaler.fit_transform(featureTrainData);
                featureParamTrainData = featurePCA.fit_transform(featureNormTrainData);
                featureNormParamTrainData = featureParamScaler.fit_transform(featureParamTrainData);
                muscleNormTrainData = muscleScaler.fit_transform(muscleTrainData);
                muscleParamTrainData = musclePCA.fit_transform(muscleNormTrainData);
                muscleNormParamTrainData = muscleParamScaler.fit_transform(muscleParamTrainData);
                featureToMuscleRegressor.fit(featureNormParamTrainData, muscleNormParamTrainData);
                # Validating
                print("Validating ...");
                featureNormValidData = featureScaler.transform(featureValidData);
                featureParamValidData = featurePCA.transform(featureNormValidData);
                featureNormParamValidData = featureParamScaler.transform(featureParamValidData);
                muscleNormParamPredData = featureToMuscleRegressor.predict(featureNormParamValidData);
                muscleParamPredData = muscleParamScaler.inverse_transform(muscleNormParamPredData);
                muscleNormPredData = musclePCA.inverse_transform(muscleParamPredData);
                musclePredData = muscleScaler.inverse_transform(muscleNormPredData);
                # Removing memories
                print("Releasing memories ...");
                del featureNormTrainData, featureParamTrainData, featureNormParamTrainData
                del featureNormValidData, featureParamValidData
                del muscleTrainData
                del muscleNormTrainData, muscleParamTrainData, muscleNormParamTrainData
                del muscleNormParamPredData, muscleParamPredData, muscleNormPredData
                del featureScaler, featurePCA, featureParamScaler
                del muscleScaler, musclePCA, muscleParamScaler
                del featureToMuscleRegressor
                gc.collect()

                #*********************** Feature to bone training & prediction
                print("#*********************** Feature to bone training & prediction");
                # Training
                print("Training ...");
                featureNormTrainData = featureScaler.fit_transform(featureTrainData);
                featureParamTrainData = featurePCA.fit_transform(featureNormTrainData);
                featureNormParamTrainData = featureParamScaler.fit_transform(featureParamTrainData);
                boneNormTrainData = boneScaler.fit_transform(boneTrainData);
                boneParamTrainData = bonePCA.fit_transform(boneNormTrainData);
                boneNormParamTrainData = boneParamScaler.fit_transform(boneParamTrainData);
                featureToBoneRegressor.fit(featureNormParamTrainData, boneNormParamTrainData);
                # Validating
                print("Validating ...");
                featureNormValidData = featureScaler.transform(featureValidData);
                featureParamValidData = featurePCA.transform(featureNormValidData);
                featureNormParamValidData = featureParamScaler.transform(featureParamValidData);
                boneNormParamPredData = featureToBoneRegressor.predict(featureNormParamValidData);
                boneParamPredData = boneParamScaler.inverse_transform(boneNormParamPredData);
                boneNormPredData = bonePCA.inverse_transform(boneParamPredData);
                bonePredData = boneScaler.inverse_transform(boneNormPredData);
                # Removing memories
                print("Releasing memories ...");
                del featureNormTrainData, featureParamTrainData, featureNormParamTrainData
                del featureNormValidData, featureParamValidData
                del boneTrainData
                del boneNormTrainData, boneParamTrainData, boneNormParamTrainData
                del boneNormParamPredData, boneParamPredData, boneNormPredData
                del featureScaler, featurePCA, featureParamScaler
                del boneScaler, bonePCA, boneParamScaler
                del featureToBoneRegressor
                gc.collect()

                #*********************** Feature to Without Joint Bone Training & prediction
                print("#*********************** Feature to Without Joint Bone Training & prediction");
                # Training
                print("Training ...");
                featureNormTrainData = featureScaler.fit_transform(featureTrainData);
                featureParamTrainData = featurePCA.fit_transform(featureNormTrainData);
                featureNormParamTrainData = featureParamScaler.fit_transform(featureParamTrainData);
                withoutJointBoneNormTrainData = withoutJointBoneScaler.fit_transform(withoutJointBoneTrainData);
                withoutJointBoneParamTrainData = withoutJointBonePCA.fit_transform(withoutJointBoneNormTrainData);
                withoutJointBoneNormParamTrainData = withoutJointBoneParamScaler.fit_transform(withoutJointBoneParamTrainData);
                featureToWithoutJointBoneRegressor.fit(featureNormParamTrainData, withoutJointBoneNormParamTrainData);
                # Validating
                print("Validating ...");
                featureNormValidData = featureScaler.transform(featureValidData);
                featureParamValidData = featurePCA.transform(featureNormValidData);
                featureNormParamValidData = featureParamScaler.transform(featureParamValidData);
                withoutJointBoneNormParamPredData = featureToWithoutJointBoneRegressor.predict(featureNormParamValidData);
                withoutJointBoneParamPredData = withoutJointBoneParamScaler.inverse_transform(withoutJointBoneNormParamPredData);
                withoutJointBoneNormPredData = withoutJointBonePCA.inverse_transform(withoutJointBoneParamPredData);
                withoutJointBonePredData = withoutJointBoneScaler.inverse_transform(withoutJointBoneNormPredData);
                # Removing memories
                print("Releasing memories ...");
                del featureNormTrainData, featureParamTrainData, featureNormParamTrainData
                del featureNormValidData, featureParamValidData
                del withoutJointBoneTrainData
                del withoutJointBoneNormTrainData, withoutJointBoneParamTrainData, withoutJointBoneNormParamTrainData
                del withoutJointBoneNormParamPredData, withoutJointBoneParamPredData, withoutJointBoneNormPredData
                del featureScaler, featurePCA, featureParamScaler
                del withoutJointBoneScaler, withoutJointBonePCA, withoutJointBoneParamScaler
                del featureToWithoutJointBoneRegressor
                gc.collect()

                #*********************** Feature to Left Ilium Bone Training & prediction
                print("#*********************** Feature to Left Ilium Bone Training & prediction");
                # Training
                print("Training ...");
                featureNormTrainData = featureScaler.fit_transform(featureTrainData);
                featureParamTrainData = featurePCA.fit_transform(featureNormTrainData);
                featureNormParamTrainData = featureParamScaler.fit_transform(featureParamTrainData);
                leftIliumBoneNormTrainData = leftIliumBoneScaler.fit_transform(leftIliumBoneTrainData);
                leftIliumBoneParamTrainData = leftIliumBonePCA.fit_transform(leftIliumBoneNormTrainData);
                leftIliumBoneNormParamTrainData = leftIliumBoneParamScaler.fit_transform(leftIliumBoneParamTrainData);
                featureToLeftIliumBoneRegressor.fit(featureNormParamTrainData, leftIliumBoneNormParamTrainData);
                # Validating
                print("Validating ...");
                featureNormValidData = featureScaler.transform(featureValidData);
                featureParamValidData = featurePCA.transform(featureNormValidData);
                featureNormParamValidData = featureParamScaler.transform(featureParamValidData);
                leftIliumBoneNormParamPredData = featureToLeftIliumBoneRegressor.predict(featureNormParamValidData);
                leftIliumBoneParamPredData = leftIliumBoneParamScaler.inverse_transform(leftIliumBoneNormParamPredData);
                leftIliumBoneNormPredData = leftIliumBonePCA.inverse_transform(leftIliumBoneParamPredData);
                leftIliumBonePredData = leftIliumBoneScaler.inverse_transform(leftIliumBoneNormPredData);
                # Removing memories
                print("Releasing memories ...");
                del featureNormTrainData, featureParamTrainData, featureNormParamTrainData
                del featureNormValidData, featureParamValidData
                del leftIliumBoneTrainData
                del leftIliumBoneNormTrainData, leftIliumBoneParamTrainData, leftIliumBoneNormParamTrainData
                del leftIliumBoneNormParamPredData, leftIliumBoneParamPredData, leftIliumBoneNormPredData
                del featureScaler, featurePCA, featureParamScaler
                del leftIliumBoneScaler, leftIliumBonePCA, leftIliumBoneParamScaler
                del featureToLeftIliumBoneRegressor
                gc.collect()

                #*********************** Feature to Right Ilium Bone Training & prediction
                print("#*********************** Feature to Right Ilium Bone Training & prediction");
                # Training
                print("Training ...");
                featureNormTrainData = featureScaler.fit_transform(featureTrainData);
                featureParamTrainData = featurePCA.fit_transform(featureNormTrainData);
                featureNormParamTrainData = featureParamScaler.fit_transform(featureParamTrainData);
                rightIliumBoneNormTrainData = rightIliumBoneScaler.fit_transform(rightIliumBoneTrainData);
                rightIliumBoneParamTrainData = rightIliumBonePCA.fit_transform(rightIliumBoneNormTrainData);
                rightIliumBoneNormParamTrainData = rightIliumBoneParamScaler.fit_transform(rightIliumBoneParamTrainData);
                featureToRightIliumBoneRegressor.fit(featureNormParamTrainData, rightIliumBoneNormParamTrainData);
                # Validating
                print("Validating ...");
                featureNormValidData = featureScaler.transform(featureValidData);
                featureParamValidData = featurePCA.transform(featureNormValidData);
                featureNormParamValidData = featureParamScaler.transform(featureParamValidData);
                rightIliumBoneNormParamPredData = featureToRightIliumBoneRegressor.predict(featureNormParamValidData);
                rightIliumBoneParamPredData = rightIliumBoneParamScaler.inverse_transform(rightIliumBoneNormParamPredData);
                rightIliumBoneNormPredData = rightIliumBonePCA.inverse_transform(rightIliumBoneParamPredData);
                rightIliumBonePredData = rightIliumBoneScaler.inverse_transform(rightIliumBoneNormPredData);
                # Removing memories
                print("Releasing memories ...");
                del featureNormTrainData, featureParamTrainData, featureNormParamTrainData
                del featureNormValidData, featureParamValidData
                del rightIliumBoneTrainData
                del rightIliumBoneNormTrainData, rightIliumBoneParamTrainData, rightIliumBoneNormParamTrainData
                del rightIliumBoneNormParamPredData, rightIliumBoneParamPredData, rightIliumBoneNormPredData
                del featureScaler, featurePCA, featureParamScaler
                del rightIliumBoneScaler, rightIliumBonePCA, rightIliumBoneParamScaler
                del featureToRightIliumBoneRegressor
                gc.collect()

                #*********************** Feature to Scarum Bone Training & prediction
                print("#*********************** Feature to Scarum Bone Training & prediction");
                # Training
                print("Training ...");
                featureNormTrainData = featureScaler.fit_transform(featureTrainData);
                featureParamTrainData = featurePCA.fit_transform(featureNormTrainData);
                featureNormParamTrainData = featureParamScaler.fit_transform(featureParamTrainData);
                sacrumBoneNormTrainData = sacrumBoneScaler.fit_transform(sacrumBoneTrainData);
                sacrumBoneParamTrainData = sacrumBonePCA.fit_transform(sacrumBoneNormTrainData);
                sacrumBoneNormParamTrainData = sacrumBoneParamScaler.fit_transform(sacrumBoneParamTrainData);
                featureToSacrumBoneRegressor.fit(featureNormParamTrainData, sacrumBoneNormParamTrainData);
                # Validating
                print("Validating ...");
                featureNormValidData = featureScaler.transform(featureValidData);
                featureParamValidData = featurePCA.transform(featureNormValidData);
                featureNormParamValidData = featureParamScaler.transform(featureParamValidData);
                sacrumBoneNormParamPredData = featureToSacrumBoneRegressor.predict(featureNormParamValidData);
                sacrumBoneParamPredData = sacrumBoneParamScaler.inverse_transform(sacrumBoneNormParamPredData);
                sacrumBoneNormPredData = sacrumBonePCA.inverse_transform(sacrumBoneParamPredData);
                sacrumBonePredData = sacrumBoneScaler.inverse_transform(sacrumBoneNormPredData);
                # Removing memories
                print("Releasing memories ...");
                del featureNormTrainData, featureParamTrainData, featureNormParamTrainData
                del featureNormValidData, featureParamValidData
                del sacrumBoneTrainData
                del sacrumBoneNormTrainData, sacrumBoneParamTrainData, sacrumBoneNormParamTrainData
                del sacrumBoneNormParamPredData, sacrumBoneParamPredData, sacrumBoneNormPredData
                del featureScaler, featurePCA, featureParamScaler
                del sacrumBoneScaler, sacrumBonePCA, sacrumBoneParamScaler
                del featureToSacrumBoneRegressor
                gc.collect()

                #*********************** Feature to Left Scaroiliac Joint Training & prediction
                print("#*********************** Feature to Left Scaroiliac Joint Training & prediction");
                # Training
                print("Training ...");
                featureNormTrainData = featureScaler.fit_transform(featureTrainData);
                featureParamTrainData = featurePCA.fit_transform(featureNormTrainData);
                featureNormParamTrainData = featureParamScaler.fit_transform(featureParamTrainData);
                leftSacroiliacJointNormTrainData = leftSacroiliacJointScaler.fit_transform(leftSacroiliacJointTrainData);
                leftSacroiliacJointParamTrainData = leftSacroiliacJointPCA.fit_transform(leftSacroiliacJointNormTrainData);
                leftSacroiliacJointNormParamTrainData = leftSacroiliacJointParamScaler.fit_transform(leftSacroiliacJointParamTrainData);
                featureToLeftSacroiliacJointRegressor.fit(featureNormParamTrainData, leftSacroiliacJointNormParamTrainData);
                # Validating
                print("Validating ...");
                featureNormValidData = featureScaler.transform(featureValidData);
                featureParamValidData = featurePCA.transform(featureNormValidData);
                featureNormParamValidData = featureParamScaler.transform(featureParamValidData);
                leftSacroiliacJointNormParamPredData = featureToLeftSacroiliacJointRegressor.predict(featureNormParamValidData);
                leftSacroiliacJointParamPredData = leftSacroiliacJointParamScaler.inverse_transform(leftSacroiliacJointNormParamPredData);
                leftSacroiliacJointNormPredData = leftSacroiliacJointPCA.inverse_transform(leftSacroiliacJointParamPredData);
                leftSacroiliacJointPredData = leftSacroiliacJointScaler.inverse_transform(leftSacroiliacJointNormPredData);
                # Removing memories
                print("Releasing memories ...");
                del featureNormTrainData, featureParamTrainData, featureNormParamTrainData
                del featureNormValidData, featureParamValidData
                del leftSacroiliacJointTrainData
                del leftSacroiliacJointNormTrainData, leftSacroiliacJointParamTrainData, leftSacroiliacJointNormParamTrainData
                del leftSacroiliacJointNormParamPredData, leftSacroiliacJointParamPredData, leftSacroiliacJointNormPredData
                del featureScaler, featurePCA, featureParamScaler
                del leftSacroiliacJointScaler, leftSacroiliacJointPCA, leftSacroiliacJointParamScaler
                del featureToLeftSacroiliacJointRegressor
                gc.collect()

                #*********************** Feature to Right Sacroiliac Joint Training & prediction
                print("#*********************** Feature to Right Sacroiliac Joint Training & prediction");
                # Training
                print("Training ...");
                featureNormTrainData = featureScaler.fit_transform(featureTrainData);
                featureParamTrainData = featurePCA.fit_transform(featureNormTrainData);
                featureNormParamTrainData = featureParamScaler.fit_transform(featureParamTrainData);
                rightSacroiliacJointNormTrainData = rightSacroiliacJointScaler.fit_transform(rightSacroiliacJointTrainData);
                rightSacroiliacJointParamTrainData = rightSacroiliacJointPCA.fit_transform(rightSacroiliacJointNormTrainData);
                rightSacroiliacJointNormParamTrainData = rightSacroiliacJointParamScaler.fit_transform(rightSacroiliacJointParamTrainData);
                featureToRightSacroiliacJointRegressor.fit(featureNormParamTrainData, rightSacroiliacJointNormParamTrainData);
                # Validating
                print("Validating ...");
                featureNormValidData = featureScaler.transform(featureValidData);
                featureParamValidData = featurePCA.transform(featureNormValidData);
                featureNormParamValidData = featureParamScaler.transform(featureParamValidData);
                rightSacroiliacJointNormParamPredData = featureToRightSacroiliacJointRegressor.predict(featureNormParamValidData);
                rightSacroiliacJointParamPredData = rightSacroiliacJointParamScaler.inverse_transform(rightSacroiliacJointNormParamPredData);
                rightSacroiliacJointNormPredData = rightSacroiliacJointPCA.inverse_transform(rightSacroiliacJointParamPredData);
                rightSacroiliacJointPredData = rightSacroiliacJointScaler.inverse_transform(rightSacroiliacJointNormPredData);
                # Removing memories
                print("Releasing memories ...");
                del featureNormTrainData, featureParamTrainData, featureNormParamTrainData
                del featureNormValidData, featureParamValidData
                del rightSacroiliacJointTrainData
                del rightSacroiliacJointNormTrainData, rightSacroiliacJointParamTrainData, rightSacroiliacJointNormParamTrainData
                del rightSacroiliacJointNormParamPredData, rightSacroiliacJointParamPredData, rightSacroiliacJointNormPredData
                del featureScaler, featurePCA, featureParamScaler
                del rightSacroiliacJointScaler, rightSacroiliacJointPCA, rightSacroiliacJointParamScaler
                del featureToRightSacroiliacJointRegressor
                gc.collect()

                #*********************** Feature to Pubic Joint Training & prediction
                print("#*********************** Feature to Pubic Joint Training & prediction");
                # Training
                print("Training ...");
                featureNormTrainData = featureScaler.fit_transform(featureTrainData);
                featureParamTrainData = featurePCA.fit_transform(featureNormTrainData);
                featureNormParamTrainData = featureParamScaler.fit_transform(featureParamTrainData);
                pubicJointNormTrainData = pubicJointScaler.fit_transform(pubicJointTrainData);
                pubicJointParamTrainData = pubicJointPCA.fit_transform(pubicJointNormTrainData);
                pubicJointNormParamTrainData = pubicJointParamScaler.fit_transform(pubicJointParamTrainData);
                featureToPubicJointRegressor.fit(featureNormParamTrainData, pubicJointNormParamTrainData);
                # Validating
                print("Validating ...");
                featureNormValidData = featureScaler.transform(featureValidData);
                featureParamValidData = featurePCA.transform(featureNormValidData);
                featureNormParamValidData = featureParamScaler.transform(featureParamValidData);
                pubicJointNormParamPredData = featureToPubicJointRegressor.predict(featureNormParamValidData);
                pubicJointParamPredData = pubicJointParamScaler.inverse_transform(pubicJointNormParamPredData);
                pubicJointNormPredData = pubicJointPCA.inverse_transform(pubicJointParamPredData);
                pubicJointPredData = pubicJointScaler.inverse_transform(pubicJointNormPredData);
                # Removing memories
                print("Releasing memories ...");
                del featureNormTrainData, featureParamTrainData, featureNormParamTrainData
                del featureNormValidData, featureParamValidData
                del pubicJointTrainData
                del pubicJointNormTrainData, pubicJointParamTrainData, pubicJointNormParamTrainData
                del pubicJointNormParamPredData, pubicJointParamPredData, pubicJointNormPredData
                del featureScaler, featurePCA, featureParamScaler
                del pubicJointScaler, pubicJointPCA, pubicJointParamScaler
                del featureToPubicJointRegressor
                gc.collect()

                #*********************** Compute validation errors
                print("#*********************** Compute validation errors")
                validatingErrors = [];
                for v in range(0, numOfValids):
                    # Debugging
                    sp.printProgressBar(v, numOfValids - 1);

                    # Forming pred bone muscle
                    predBoneMuscleVertices = np.copy(tempPelvicBoneMuscle.vertices);
                    predBoneMuscleVertices[muscleVerIndices] = musclePredData[v].reshape(-1, 3);
                    predBoneMuscleVertices[leftIliumBoneVerIndices] = leftIliumBonePredData[v].reshape(-1, 3);
                    predBoneMuscleVertices[rightIliumBoneVerIndices] = rightIliumBonePredData[v].reshape(-1, 3);
                    predBoneMuscleVertices[sacrumBoneVerIndices] = sacrumBonePredData[v].reshape(-1, 3);
                    predBoneMuscleVertices[leftSacroiliacJointVerIndices] = leftSacroiliacJointPredData[v].reshape(-1, 3);
                    predBoneMuscleVertices[rightSacroiliacJointVerIndices] = rightSacroiliacJointPredData[v].reshape(-1, 3);
                    predBoneMuscleVertices[pubicJointVerIndices] = pubicJointPredData[v].reshape(-1, 3);

                    # Getting valid bone muscle
                    validBoneMuscleVertices = boneMuscleValidData[v].reshape(-1, 3);

                    # Computing distances
                    nearestValidBoneMuscleVertices = sp.estimateNearestPointsFromPoints(predBoneMuscleVertices, validBoneMuscleVertices);
                    distances = np.linalg.norm(predBoneMuscleVertices - nearestValidBoneMuscleVertices, axis=1);
                    meanDistance = np.mean(distances);
                    validatingErrors.append(meanDistance);
                validatingErrors = np.array(validatingErrors);

                #*********************** Saving validating errors to file
                print("#*********************** Saving validating errors to file");
                sp.saveCompressedArray(sp.pathJoin(outFolder, f"ValidatingErrors_{featSelIndex}_{validIndex}_{numComps}.npz"), validatingErrors);

    # Finished processing
    print("Finished.");

#************************* ROI BASED WITH DEEP NEURAL NETWORK REGRESSION

#******************************************************* MAIN FUNCTION
def main():
    # Clear screen
    os.system("cls");

    # Running function
    crossValidation_globalBased_SSR_featureToFullStructure();

if __name__ == "__main__":
    main()
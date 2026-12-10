#******************************************************* SUPPORTING BUFFERS
from SupportingBuffers import *
import trimesh;
from scipy.interpolate import RBFInterpolator;

#******************************************************* MAIN PROCESSING FUNCTIONS
def dataProcessing_generateSubjectIDs():
    # Initialize
    print("Generating subject IDs ...");

    #  Getting the list of file name with extension
    print("Getting the list of file name with extension ply ...");
    meshFileNames = sp.getFileNamesWithExtension(processedBoneFolder, ".ply");
    
    # Getting the subject IDs
    print("Getting the subject IDs ...");
    numbers = set()
    for fname in meshFileNames:
        match = re.match(r"(\d+)-", fname)
        if match: numbers.add(match.group(1))
    subjectIDs = sorted(numbers, key=lambda x: int(x));
    print("\t The first 5 subject IDs: ", subjectIDs[:5]);

    # Save the subject IDs to file
    print("Save the subject IDs to file ...");
    sp.saveStringListToFile(debugFolder + "/SubjectIDs.txt", subjectIDs);

    # Finished processing
    print("Finished processing.");
def dataProcessing_checkNumberOfPickedFeaturePoints():
    # Initialize
    print("dataProcessing_checkNumberOfPickedFeaturePoints");

    # Reading subject IDs
    print("Reading subject IDs ...");
    subjectIDs = sp.readListOfStrings(subjectIDFilePath);
    numSubjects = len(subjectIDs);
    print("\t The number of subject: ", len(subjectIDs));

    # Checking points
    print("Checking points ...");
    targetNumPoints = 53;
    for i in range(numSubjects):
        # Debugging
        sp.printProgressBar(i, numSubjects - 1, inPrefix="Checking: ");
        subjectID = subjectIDs[i];

        # Reading feature
        pickPointFilePath = sp.pathJoin(processedBoneFolder, f"{subjectID}-PelvisBoneMesh_picked_points.pp");
        pickPoints = sp.readPointsFromPPFile(pickPointFilePath);

        # Num of points
        numOfPoints = len(pickPoints);

        # Checking
        if (numOfPoints < targetNumPoints): print("\t The subject ID: ", subjectID, " cannot have enought points.");

    # Finished processing.
    print("Finished processing.");
def dataProcessing_checkProcessDataFiles():
    # Initialize
    print("dataProcessing_checkProcessDataFiles");

    # Reading subject IDs
    print("Reading subject IDs ...");
    subjectIDs = sp.readListOfStrings(subjectIDFilePath);
    numSubjects = len(subjectIDs);
    print("\t The number of subject: ", len(subjectIDs));

    # Checking points
    print("Checking points ...");
    for i in range(numSubjects):
        # Debugging
        sp.printProgressBar(i, numSubjects - 1, inPrefix="Checking: ");
        subjectID = subjectIDs[i];

        # Getting file paths
        boneFilePath = sp.pathJoin(processedBoneFolder, f"{subjectID}-PelvisBoneMesh.ply");
        pickedPointFilePath = sp.pathJoin(processedBoneFolder, f"{subjectID}-PelvisBoneMesh_picked_points.pp");
        boneShapeFilePath = sp.pathJoin(processedBoneFolder, f"{subjectID}-PelvisBoneShape.ply");

        # Checking file
        boneFileOK = sp.fileExists(boneFilePath);
        pickedPointOK = sp.fileExists(pickedPointFilePath);
        boneShapeOK = sp.fileExists(boneShapeFilePath);

        # Checking
        if not (boneFileOK and pickedPointOK and boneShapeOK):
            print("\t The subject:", subjectID, "cannot have enough data file.");

    # Finished processing.
    print("Finished processing.");
def dataProcessing_personalizePelvisStructure():
    # Initializing
    print("Initializing ...");
    if (len(sys.argv) < 3):
        print("\t Please input the command as the following: [ProgramName] [StartIndex] [EndIndex]"); return;
    startIndex = int(sys.argv[1]); endIndex = int(sys.argv[2]);    
    
    # Reading processing IDs
    print("Reading processing IDs ...");
    processingIDs = sp.readListOfStrings(subjectIDFilePath);
    numSubjects = len(processingIDs);
    if (numSubjects == 0): 
        print("\t Cannot read the subject IDs."); exit();

    # Getting template data
    print("Getting template data ...");
    tempPelvisBoneMuscleMesh = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMuscles.ply");
    tempPelvisMuscleMesh = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisMuscles.ply");
    tempPelvicShape = sp.readMesh(templatePelvicBoneMuscleFolder + "/TemplatePelvisCoarseShape.ply");
    tempPelvicBone = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMesh.ply");
    tempWithoutJointPelvisMesh = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMeshWithOutJoints.ply");
    tempLeftIliumMesh = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMesh_LeftIlium.ply");
    tempRightIliumMesh = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMesh_RightIlium.ply");
    tempSacrumMesh = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMesh_Sacrum.ply");
    tempLeftSacroiliacJointMesh = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMesh_LeftSacroiliacJoint.ply");
    tempRightSacroiliacJointMesh = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMesh_RightSacroiliacJoint.ply");
    tempPubicJointMesh = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMesh_PubicJoint.ply");

    tempToTarFeatureMapping = sp.readMatrixFromCSVFile(templatePelvicBoneMuscleFolder + "/FromTemplateToTargetFeatureMapping.csv").astype(int).reshape(-1);
    
    tempPelvicFeatures = sp.readPointsFromPPFile(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMesh_picked_points.pp");
    pelvicFeatureBaryCoordsOnShape, pelvicFeatureBaryIndicesOnShape  = sp.computeBarycentricCoordinates(tempPelvicShape, tempPelvicFeatures);
    pelvicFeatureBaryCoordsOnMesh, pelvicFeatureBaryIndicesOnMesh = sp.computeBarycentricCoordinates(tempPelvicBone, tempPelvicFeatures);
    
    leftIliumFeatureIndices = sp.readIndicesFromCSVFile(templatePelvicBoneMuscleFolder + "/LeftIliumFeatureIndices.csv");
    rightIliumFeatureIndices = sp.readIndicesFromCSVFile(templatePelvicBoneMuscleFolder + "/RightIliumFeatureIndices.csv");
    sacrumFeatureIndices = sp.readIndicesFromCSVFile(templatePelvicBoneMuscleFolder + "/SacrumFeatureIndices.csv");
    
    tempLeftSacroiliacJointFeatures = sp.readPointsFromPPFile(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMesh_LeftSacroiliacJoint_picked_points.pp");
    tempRightSacroiliacJointFeatures = sp.readPointsFromPPFile(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMesh_RightSacroiliacJoint_picked_points.pp");
    tempPubicJointFeatures = sp.readPointsFromPPFile(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMesh_PubicJoint_picked_points.pp");
    tempPelvisMuscleFeatures = sp.readPointsFromPPFile(templatePelvicBoneMuscleFolder + "/TempPelvisMuscles_picked_points.pp");

    leftSacroiliacJointFeatureBaryCoords, leftSacroiliacJointFeatureBaryIndices = sp.computeBarycentricCoordinates(tempWithoutJointPelvisMesh, tempLeftSacroiliacJointFeatures);
    rightSacroiliacJointFeatureBaryCoords, rightSacroiliacJointFeatureBaryIndices = sp.computeBarycentricCoordinates(tempWithoutJointPelvisMesh, tempRightSacroiliacJointFeatures);
    pubicJointFeatureBaryCoords, pubicJointFeatureBaryIndices = sp.computeBarycentricCoordinates(tempWithoutJointPelvisMesh, tempPubicJointFeatures);
    pelvisMuscleFeatureBaryCoords, pelvisMuscleFeatureBaryIndices = sp.computeBarycentricCoordinates(tempPelvicBone, tempPelvisMuscleFeatures);
    
    leftSacroiliacJointFeatureBaryIndices = sp.transferFaceIndicesToOtherMesh(leftSacroiliacJointFeatureBaryIndices, tempWithoutJointPelvisMesh, tempPelvicBone);
    rightSacroiliacJointFeatureBaryIndices = sp.transferFaceIndicesToOtherMesh(rightSacroiliacJointFeatureBaryIndices, tempWithoutJointPelvisMesh, tempPelvicBone);
    pubicJointFeatureBaryIndices = sp.transferFaceIndicesToOtherMesh(pubicJointFeatureBaryIndices, tempWithoutJointPelvisMesh, tempPelvicBone);
        
    pelvisBoneVertexIndices = sp.estimateNearestIndicesKDTreeBased(tempPelvicBone.vertices, tempPelvisBoneMuscleMesh.vertices);
    pelvisMuscleVertexIndices = sp.estimateNearestIndicesKDTreeBased(tempPelvisMuscleMesh.vertices, tempPelvisBoneMuscleMesh.vertices);
    leftIliumVertexIndices = sp.estimateNearestIndicesKDTreeBased(tempLeftIliumMesh.vertices, tempPelvisBoneMuscleMesh.vertices);
    rightIliumVertexIndices = sp.estimateNearestIndicesKDTreeBased(tempRightIliumMesh.vertices, tempPelvisBoneMuscleMesh.vertices);
    sacrumVertexIndices = sp.estimateNearestIndicesKDTreeBased(tempSacrumMesh.vertices, tempPelvisBoneMuscleMesh.vertices);
    leftSacroiliacJointVertexIndices = sp.estimateNearestIndicesKDTreeBased(tempLeftSacroiliacJointMesh.vertices, tempPelvisBoneMuscleMesh.vertices);
    rightSacroiliacJointVertexIndices = sp.estimateNearestIndicesKDTreeBased(tempRightSacroiliacJointMesh.vertices, tempPelvisBoneMuscleMesh.vertices);
    pubicJointVertexIndices = sp.estimateNearestIndicesKDTreeBased(tempPubicJointMesh.vertices, tempPelvisBoneMuscleMesh.vertices);    
    
    # Processing for each subject
    print("Processing for each subject ...");
    executionTimeValue = [];
    for i in range(startIndex, endIndex + 1):
        # Debugging 
        sID = processingIDs[i];
        print("/****************************************** Processing subject: ", i, " with ID: ", sID);
        start = time.time();

        # Checking for processed pelvic bone meshes and next
        print("Checking the processed pelvic bone muscle meshes ...", end="");
        perPelvicBoneMuscleFilePath = sp.pathJoin(personalizedStructureFolder, f"{sID}-PersonalizedPelvisBoneMuscleMesh.ply");
        perPelvicBoneMuscleProcessed = sp.fileExists(perPelvicBoneMuscleFilePath);
        if (perPelvicBoneMuscleProcessed):
            print(" -> the current subject is ok.");
            continue;
        print("");

        # Reading target information
        print("Reading target information ...");
        targetPelvicShape = sp.readMesh(processedBoneFolder + f"/{sID}-PelvisBoneShape.ply");
        targetPelvisBone = sp.readMesh(processedBoneFolder + f"/{sID}-PelvisBoneMesh.ply");
        targetPelvicFeatures = sp.readPointsFromPPFile(processedBoneFolder + f"/{sID}-PelvisBoneMesh_picked_points.pp");
        # Auto-detect whether landmark index mapping is needed (Cohort 1 vs Cohort 2 / New Mexico)
        svd_raw = sp.estimateRigidSVDTransform(tempPelvicFeatures, targetPelvicFeatures);
        err_raw = np.mean(np.linalg.norm(sp.transform3DPoints(tempPelvicFeatures, svd_raw) - targetPelvicFeatures, axis=1));
        
        targetPelvicFeatures_mapped = targetPelvicFeatures[tempToTarFeatureMapping];
        svd_mapped = sp.estimateRigidSVDTransform(tempPelvicFeatures, targetPelvicFeatures_mapped);
        err_mapped = np.mean(np.linalg.norm(sp.transform3DPoints(tempPelvicFeatures, svd_mapped) - targetPelvicFeatures_mapped, axis=1));
        
        if err_mapped < err_raw:
            targetPelvicFeatures = targetPelvicFeatures_mapped;
            print(f"        -> Applied landmark mapping (error reduced from {err_raw*100:.1f}cm to {err_mapped*100:.1f}cm)");
        else:
            print(f"        -> Kept original landmark sequence (error: {err_raw*100:.1f}cm)");

        # Fixing the target information
        print("Fixing the target information ...");
        targetPelvicShape = sp.fixMesh(targetPelvicShape);
        targetPelvisBone = sp.fixMesh(targetPelvisBone);

        # Prepare the aligned buffers
        print("Preparing the aligned buffers ...");
        alignedPelvicShape = sp.cloneMesh(tempPelvicShape);
        alignedPelvicBone = sp.cloneMesh(tempPelvicBone);
        alignedPelvicFeatures = tempPelvicFeatures.copy();
                
        # Deform using the rigid transform 
        print("Deform using the rigid transform ...");
        svdTransform = sp.estimateRigidSVDTransform(alignedPelvicFeatures, targetPelvicFeatures);
        alignedPelvicShape.vertices = sp.transform3DPoints(alignedPelvicShape.vertices, svdTransform);
        alignedPelvicFeatures = sp.transform3DPoints(alignedPelvicFeatures, svdTransform);
        
        # Deform using the affine transform
        print("Deforming using the affine transform ...");
        affineTransform = sp.estimateAffineTransform3D(alignedPelvicFeatures, targetPelvicFeatures);
        alignedPelvicShape = sp.transformMesh(alignedPelvicShape, affineTransform);
        alignedPelvicFeatures = sp.transform3DPoints(alignedPelvicFeatures, affineTransform);

        # Deforming using the radial basis function
        print("Deforming using the raial basis function ...");
        pelvicFeatureDifferences = targetPelvicFeatures - alignedPelvicFeatures;
        rbf = RBFInterpolator(alignedPelvicFeatures, pelvicFeatureDifferences, kernel='thin_plate_spline', smoothing=1e-3);
        pelvicShapeVertexDisplacements = rbf(alignedPelvicShape.vertices);
        alignedPelvicShape.vertices = alignedPelvicShape.vertices + pelvicShapeVertexDisplacements;
        alignedPelvicFeatures = sp.reconstructPointsFromBaryCentric(alignedPelvicShape, pelvicFeatureBaryCoordsOnShape, pelvicFeatureBaryIndicesOnShape);

        # Deform using the non-rigid ICP registration
        print("Deform using the non-rigid ICP registration ...");
        alignedPelvisShapeVertices = trimesh.registration.nricp_amberg(
            source_mesh=alignedPelvicShape,
            target_geometry=targetPelvicShape,
            source_landmarks=(pelvicFeatureBaryIndicesOnShape, pelvicFeatureBaryCoordsOnShape),
            target_positions=targetPelvicFeatures
        )
        alignedPelvicShape.vertices = alignedPelvisShapeVertices.copy(); 
        del(alignedPelvisShapeVertices); gc.collect();

        # Project deformed shape to the target shape
        print("Project deformed shape to the taret shape ...");
        alignedPelvicShape.vertices = sp.estimateNearestPointsFromPoints(alignedPelvicShape.vertices, targetPelvicShape.vertices);        

        # Deform the template pelvis mesh to def pelvis shape
        print("Deform template pelvis mesh to def pelvis shape ...");
        print("\t Using the rigid transform ...");
        deformedPelvisShape = sp.cloneMesh(tempPelvicShape);
        deformedPelvisBoneMuscleMesh = sp.cloneMesh(tempPelvisBoneMuscleMesh);
        svdTransform = sp.estimateRigidSVDTransform(deformedPelvisShape.vertices, alignedPelvicShape.vertices);
        deformedPelvisShape.vertices = sp.transform3DPoints(deformedPelvisShape.vertices, svdTransform);
        deformedPelvisBoneMuscleMesh.vertices = sp.transform3DPoints(deformedPelvisBoneMuscleMesh.vertices, svdTransform);

        print("\t Using the non-rigid transform ...");
        affineTransform = sp.estimateAffineTransform3D(deformedPelvisShape.vertices, alignedPelvicShape.vertices);
        deformedPelvisShape.vertices = sp.transform3DPoints(deformedPelvisShape.vertices, affineTransform);
        deformedPelvisBoneMuscleMesh.vertices = sp.transform3DPoints(deformedPelvisBoneMuscleMesh.vertices, affineTransform);

        print("\t Using the radial basic function ...");
        deformedToAlignedShapeVertexDisplacements = alignedPelvicShape.vertices - deformedPelvisShape.vertices;
        rbf = RBFInterpolator(deformedPelvisShape.vertices, deformedToAlignedShapeVertexDisplacements, kernel='thin_plate_spline', smoothing=1e-3);
        deformedPelvisBoneMuscleVertexDisplacements = rbf(deformedPelvisBoneMuscleMesh.vertices);
        deformedPelvisBoneMuscleMesh.vertices = deformedPelvisBoneMuscleMesh.vertices + deformedPelvisBoneMuscleVertexDisplacements;
        del(deformedPelvisShape, deformedToAlignedShapeVertexDisplacements, svdTransform, affineTransform, rbf, deformedPelvisBoneMuscleVertexDisplacements); gc.collect();
        
        # Try to deform the pelvis mesh using the ROI shape
        print("Try to deform the pelvis mesh using the ROI shape ...");
        ## Getting the ROI meshes
        print("\t Getting the ROI meshes ...");
        deformedPelvisMesh = sp.cloneMesh(tempPelvicBone);
        deformedPelvisMuscleMesh = sp.cloneMesh(tempPelvisMuscleMesh);
        deformedLeftIliumMesh = sp.cloneMesh(tempLeftIliumMesh);
        deformedRightIliumMesh = sp.cloneMesh(tempRightIliumMesh);
        deformedSacrumMesh = sp.cloneMesh(tempSacrumMesh);
        deformedLeftSacroiliacJointMesh = sp.cloneMesh(tempLeftSacroiliacJointMesh);
        deformedRightSacroiliacJointMesh = sp.cloneMesh(tempRightSacroiliacJointMesh);
        deformedPubicJointMesh = sp.cloneMesh(tempPubicJointMesh);        
        
        deformedPelvisMesh.vertices = deformedPelvisBoneMuscleMesh.vertices[pelvisBoneVertexIndices];
        deformedPelvisMuscleMesh.vertices = deformedPelvisBoneMuscleMesh.vertices[pelvisMuscleVertexIndices];
        deformedLeftIliumMesh.vertices = deformedPelvisBoneMuscleMesh.vertices[leftIliumVertexIndices];
        deformedRightIliumMesh.vertices = deformedPelvisBoneMuscleMesh.vertices[rightIliumVertexIndices];
        deformedSacrumMesh.vertices = deformedPelvisBoneMuscleMesh.vertices[sacrumVertexIndices];
        deformedLeftSacroiliacJointMesh.vertices = deformedPelvisBoneMuscleMesh.vertices[leftSacroiliacJointVertexIndices];
        deformedRightSacroiliacJointMesh.vertices = deformedPelvisBoneMuscleMesh.vertices[rightSacroiliacJointVertexIndices];
        deformedPubicJointMesh.vertices = deformedPelvisBoneMuscleMesh.vertices[pubicJointVertexIndices];

        ## Getting ROI features
        print("\t Getting the ROI features ...");
        deformedFullPelvisFeatures = sp.reconstructPointsFromBaryCentric(deformedPelvisMesh, pelvicFeatureBaryCoordsOnMesh, pelvicFeatureBaryIndicesOnMesh);
        deformedLeftIliumFeatures = deformedFullPelvisFeatures[leftIliumFeatureIndices];
        deformedRightIliumFeatures = deformedFullPelvisFeatures[rightIliumFeatureIndices];
        deformedSacrumFeatures = deformedFullPelvisFeatures[sacrumFeatureIndices];      

        ## Compute bary coords for ROI features
        print("\t Compute bary coords for ROI features ...");
        leftIliumFeatureBaryCoords, leftIliumFeatureBaryIndices  = sp.computeBarycentricCoordinates(deformedLeftIliumMesh, deformedLeftIliumFeatures);
        rightIliumFeatureBaryCoords, rightIliumFeatureBaryIndices  = sp.computeBarycentricCoordinates(deformedRightIliumMesh, deformedRightIliumFeatures);
        sacrumFeatureBaryCoords, sacrumFeatureBaryIndices  = sp.computeBarycentricCoordinates(deformedSacrumMesh, deformedSacrumFeatures);
        
        ## Compute the target ROI features
        print("\t Compute target ROI features ...");
        targetLeftIliumFeatures = targetPelvicFeatures[leftIliumFeatureIndices];
        targetRightIliumFeatures = targetPelvicFeatures[rightIliumFeatureIndices];
        targetSacrumFeatures = targetPelvicFeatures[sacrumFeatureIndices];

        ## Deform leftIliumMesh to the target mesh
        print("\t Deform leftIliumMesh to the target mesh ...");
        personalizedLeftIliumMeshVertices = trimesh.registration.nricp_amberg(
            source_mesh=deformedLeftIliumMesh,
            target_geometry=targetPelvisBone,
            source_landmarks=(leftIliumFeatureBaryIndices, leftIliumFeatureBaryCoords),
            target_positions=targetLeftIliumFeatures
        )
        personalizedLeftIliumMesh = sp.cloneMesh(deformedLeftIliumMesh);
        personalizedLeftIliumMesh.vertices = personalizedLeftIliumMeshVertices.copy();
        del(personalizedLeftIliumMeshVertices); gc.collect();

        ## Deform rightIliumMesh to the target mesh
        print("\t Deform rightIliumMesh to the target mesh ...");
        personalizedRightIliumMeshVertices = trimesh.registration.nricp_amberg(
            source_mesh=deformedRightIliumMesh,
            target_geometry=targetPelvisBone,
            source_landmarks=(rightIliumFeatureBaryIndices, rightIliumFeatureBaryCoords),
            target_positions=targetRightIliumFeatures
        )
        personalizedRightIliumMesh = sp.cloneMesh(deformedRightIliumMesh);
        personalizedRightIliumMesh.vertices = personalizedRightIliumMeshVertices.copy();
        del(personalizedRightIliumMeshVertices); gc.collect();

        ## Deform sacrum to the target mesh
        print("\t Deform sacrum to the target mesh ...");
        personalizedSacrumMeshVertices = trimesh.registration.nricp_amberg(
            source_mesh=deformedSacrumMesh,
            target_geometry=targetPelvisBone,
            source_landmarks=(sacrumFeatureBaryIndices, sacrumFeatureBaryCoords),
            target_positions=targetSacrumFeatures
        )
        personalizedSacrumMesh = sp.cloneMesh(deformedSacrumMesh);
        personalizedSacrumMesh.vertices = personalizedSacrumMeshVertices.copy();
        del(personalizedSacrumMeshVertices); gc.collect();

        ## Forming personalized pelvis bone muscle mesh
        print("\t Forming personalized pelvis bone muscle mesh ...");
        personalizedPelvisBoneMuscleMesh = sp.cloneMesh(deformedPelvisBoneMuscleMesh);
        personalizedPelvisBoneMuscleMesh.vertices[leftIliumVertexIndices] = personalizedLeftIliumMesh.vertices;
        personalizedPelvisBoneMuscleMesh.vertices[rightIliumVertexIndices] = personalizedRightIliumMesh.vertices;
        personalizedPelvisBoneMuscleMesh.vertices[sacrumVertexIndices] = personalizedSacrumMesh.vertices;
        personalizedPelvisMesh = sp.cloneMesh(deformedPelvisMesh);
        personalizedPelvisMesh.vertices = personalizedPelvisBoneMuscleMesh.vertices[pelvisBoneVertexIndices];

        # Deform the pelvis muscle
        print("Deforming the pelvis muscle ...");
        deformedPelvisMuscleFeatures = sp.reconstructPointsFromBaryCentric(deformedPelvisMesh, pelvisMuscleFeatureBaryCoords, pelvisMuscleFeatureBaryIndices);
        personalizedPelvisMusceFeatures = sp.reconstructPointsFromBaryCentric(personalizedPelvisMesh, pelvisMuscleFeatureBaryCoords, pelvisMuscleFeatureBaryIndices);
        deformedToPersonalizedPelvisMuscleFeatureDisplacements = personalizedPelvisMusceFeatures - deformedPelvisMuscleFeatures;
        rbf = RBFInterpolator(deformedPelvisMuscleFeatures, 
                              deformedToPersonalizedPelvisMuscleFeatureDisplacements, 
                              kernel='thin_plate_spline', 
                              smoothing=1e-3);
        personalizedPelvisMuscleVertexDisplacements = rbf(deformedPelvisMuscleMesh.vertices);
        personalizedPelvisMuscleMesh = sp.cloneMesh(deformedPelvisMuscleMesh);
        personalizedPelvisMuscleMesh.vertices = deformedPelvisMuscleMesh.vertices + personalizedPelvisMuscleVertexDisplacements;
        del(deformedPelvisMuscleFeatures, personalizedPelvisMusceFeatures, deformedToPersonalizedPelvisMuscleFeatureDisplacements, 
            rbf, personalizedPelvisMuscleVertexDisplacements); gc.collect();

        # Comptue the personalized pelvis muscle meshes
        print("Computing the personalized pelvis muscle meshes ...");
        personalizedPelvisBoneMuscleMesh = sp.cloneMesh(deformedPelvisBoneMuscleMesh);
        personalizedPelvisBoneMuscleMesh.vertices[pelvisBoneVertexIndices] = personalizedPelvisMesh.vertices;
        personalizedPelvisBoneMuscleMesh.vertices[pelvisMuscleVertexIndices] = personalizedPelvisMuscleMesh.vertices;
        
        # Save the personalized results
        print("Save the personalized results ...");
        sp.saveMeshToPLY(sp.pathJoin(personalizedStructureFolder, f"{sID}-PersonalizedPelvisBoneMuscleMesh.ply"), personalizedPelvisBoneMuscleMesh);
        del(personalizedPelvisBoneMuscleMesh); gc.collect();
    
        # Computing times
        end = time.time();
        executionTime = (end - start);
        executionTimeValue.append(executionTime);
    executionTimeValue = np.array(executionTimeValue);
    sp.saveMatrixToCSVFile(sp.pathJoin(personalizedStructureFolder, "ExecutionTime.csv"), executionTimeValue);

    # Finished 
    print("Finished.");
def dataProcessing_normalizedPelvicStructures():
    # Initializing
    print("Initializing ...");

    # Reading subject IDs 
    print("Reading subject IDs ...");
    processingIDs = sp.readListOfStrings(subjectIDFilePath);
    numSubjects = len(processingIDs);
    if (numSubjects == 0): 
        print("\t Cannot read the subject IDs."); exit();

    # Register the first subject to the center of coordinate system
    print("Register the first subject to the center of coordinate system ...");
    firstSubjectID = processingIDs[0];
    firstPath = sp.pathJoin(personalizedStructureFolder, f"{firstSubjectID}-PersonalizedPelvisBoneMuscleMesh.ply");
    if not sp.fileExists(firstPath):
        print(f"\t [Error] Reference subject file '{firstPath}' does not exist.");
        print(f"\t Please run personalization (Step 1) first: python ROIFeatureToPelvis_DataProcessing.py 0 0");
        return;
    firstPelvicStructure = sp.readMesh(firstPath);
    firstPelvicCentroid = sp.computeMeshCentroid(firstPelvicStructure);
    originCentroid = np.array([0, 0, 0]);
    toOriginTransform = sp.estimateTransMatrixFromPointToPoint(firstPelvicCentroid, originCentroid);
    firstPelvicStructure = sp.transformMesh(firstPelvicStructure, toOriginTransform);

    # Processing for each subject
    print("******************************************* Processing for each subject ...");
    for s in range(0, numSubjects):
        # Debugging
        sp.printProgressBar(s, numSubjects - 1, inPrefix="Processing subject: " + processingIDs[s]);
        sID = processingIDs[s];

        # Reading target mesh 
        perPelvicStructurePath = sp.pathJoin(personalizedStructureFolder, f"{sID}-PersonalizedPelvisBoneMuscleMesh.ply");
        if not sp.fileExists(perPelvicStructurePath):
            print("\t File does not exist: ", perPelvicStructurePath);
            continue;
        perPelvicStructure = sp.readMesh(perPelvicStructurePath);
        if (len(perPelvicStructure.vertices) == 0): print("\t Cannot process the subject with ID: ", sID); continue;

        # Esimate rigid transform
        toFirstTransform = sp.estimateRigidSVDTransform(perPelvicStructure.vertices, firstPelvicStructure.vertices);

        # Transorm the structure
        perPelvicStructure = sp.transformMesh(perPelvicStructure, toFirstTransform);

        # Save the normalized structure to file
        sp.saveMeshToPLY(sp.pathJoin(normalizedStructureFolder, f"{sID}-NormalizedPelvicBoneMuscle.ply"), perPelvicStructure);

    # Finished processing
    print("Finished processing.");
def dataProcessing_getROIStructures():
    # Initializing
    if len(sys.argv) >= 4 and sys.argv[1].lower() in ["roi", "getroi"]:
        startIndex = int(sys.argv[2]); endIndex = int(sys.argv[3]);
    elif len(sys.argv) >= 3 and sys.argv[1].isdigit():
        startIndex = int(sys.argv[1]); endIndex = int(sys.argv[2]);
    else:
        print("\t Usage: python ROIFeatureToPelvis_DataProcessing.py roi [StartIndex] [EndIndex]"); return;

    # Getting the subject IDs
    processingIDs = sp.readListOfStrings(subjectIDFilePath);
    numSubjects = len(processingIDs);
    if (numSubjects == 0): 
        print("\t Cannot read the subject IDs."); exit();

    # Reading template data
    print("Reading template data ...");
    tempPelvicBoneMuscle = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMuscles.ply");
    tempPelvicMuscle = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisMuscles.ply");
    tempPelvicShape = sp.readMesh(templatePelvicBoneMuscleFolder + "/TemplatePelvisCoarseShape.ply");
    tempPelvicBone = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMesh.ply");
    tempWithoutJointPelvicBone = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMeshWithOutJoints.ply");
    tempLeftIliumBone = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMesh_LeftIlium.ply");
    tempRightIliumBone = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMesh_RightIlium.ply");
    tempSacrumBone = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMesh_Sacrum.ply");
    tempLeftSacroiliacJoint = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMesh_LeftSacroiliacJoint.ply");
    tempRightSacroiliacJoint = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMesh_RightSacroiliacJoint.ply");
    tempPubicJoint = sp.readMesh(templatePelvicBoneMuscleFolder + "/TempPelvisBoneMesh_PubicJoint.ply");

    # Estimating the ROI indices
    print("Estimating the roi indices ...");
    muscleVerIndices = sp.estimateNearestIndicesKDTreeBased(tempPelvicMuscle.vertices, tempPelvicBoneMuscle.vertices);
    boneVerIndices = sp.estimateNearestIndicesKDTreeBased(tempPelvicBone.vertices, tempPelvicBoneMuscle.vertices);
    withoutJointBoneVerIndices = sp.estimateNearestIndicesKDTreeBased(tempWithoutJointPelvicBone.vertices, tempPelvicBoneMuscle.vertices);
    leftIliumBoneVerIndices = sp.estimateNearestIndicesKDTreeBased(tempLeftIliumBone.vertices, tempPelvicBoneMuscle.vertices);
    rightIliumBoneVerIndices = sp.estimateNearestIndicesKDTreeBased(tempRightIliumBone.vertices, tempPelvicBoneMuscle.vertices);
    sacrumBoneVerIndices = sp.estimateNearestIndicesKDTreeBased(tempSacrumBone.vertices, tempPelvicBoneMuscle.vertices);
    leftSacroiliacJointVerIndices = sp.estimateNearestIndicesKDTreeBased(tempLeftSacroiliacJoint.vertices, tempPelvicBoneMuscle.vertices);
    rightSacroiliacJointVerIndices = sp.estimateNearestIndicesKDTreeBased(tempRightSacroiliacJoint.vertices, tempPelvicBoneMuscle.vertices);
    pubicJointVerIndices = sp.estimateNearestIndicesKDTreeBased(tempPubicJoint.vertices, tempPelvicBoneMuscle.vertices);

    # Processing for each subject
    print("Processing for each subject ...");
    for s in range(startIndex, endIndex + 1):
        # Debugging
        sp.printProgressBar(s, numSubjects - 1, inPrefix=f"Processing subject {processingIDs[s]}: " );
        subjectID = processingIDs[s];

        # Reading personalized structures
        personalizedPelvicBoneMuscle = sp.readMesh(personalizedStructureFolder + f"/{subjectID}-PersonalizedPelvisBoneMuscleMesh.ply");
        if (len(personalizedPelvicBoneMuscle.vertices) == 0):
            print("\t Cannot read the personalized structure of the subject: ", subjectID); exit();

        # Getting the ROI structures
        muscle = sp.cloneMesh(tempPelvicMuscle);
        bone = sp.cloneMesh(tempPelvicBone);
        withoutJointBone = sp.cloneMesh(tempWithoutJointPelvicBone);
        leftIliumBone = sp.cloneMesh(tempLeftIliumBone);
        rightIliumBone = sp.cloneMesh(tempRightIliumBone);
        leftSacroiliacJoint = sp.cloneMesh(tempLeftSacroiliacJoint);
        rightSacroiliacJoint = sp.cloneMesh(tempRightSacroiliacJoint);
        pubicJoint = sp.cloneMesh(tempPubicJoint);

        # Update the vertices
        muscle.vertices = personalizedPelvicBoneMuscle.vertices[muscleVerIndices];
        muscle.vertices = personalizedPelvicBoneMuscle.vertices[muscleVerIndices];
        muscle.vertices = personalizedPelvicBoneMuscle.vertices[muscleVerIndices];
        muscle.vertices = personalizedPelvicBoneMuscle.vertices[muscleVerIndices];
        muscle.vertices = personalizedPelvicBoneMuscle.vertices[muscleVerIndices];
        muscle.vertices = personalizedPelvicBoneMuscle.vertices[muscleVerIndices];
        muscle.vertices = personalizedPelvicBoneMuscle.vertices[muscleVerIndices];
        muscle.vertices = personalizedPelvicBoneMuscle.vertices[muscleVerIndices];


#******************************************************* MAIN FUNCTION
def main():
    if len(sys.argv) >= 2 and sys.argv[1].lower() in ["norm", "normalize", "normalization"]:
        dataProcessing_normalizedPelvicStructures()
    elif len(sys.argv) >= 2 and sys.argv[1].lower() in ["roi", "getroi"]:
        dataProcessing_getROIStructures()
    elif len(sys.argv) >= 3 and sys.argv[1].isdigit() and sys.argv[2].isdigit():
        dataProcessing_personalizePelvisStructure()
    else:
        print("=== ROIFeatureToPelvis Data Processing Pipeline ===")
        print("Usage:")
        print("  Step 1 - Personalize meshes: python ROIFeatureToPelvis_DataProcessing.py <startIndex> <endIndex>")
        print("           Example: python ROIFeatureToPelvis_DataProcessing.py 0 0")
        print("  Step 2 - Normalize meshes:   python ROIFeatureToPelvis_DataProcessing.py normalize")
        print("  Step 3 - Extract ROI:        python ROIFeatureToPelvis_DataProcessing.py roi <startIndex> <endIndex>")
        print("           Example: python ROIFeatureToPelvis_DataProcessing.py roi 0 0")
if __name__ == "__main__":
    main()
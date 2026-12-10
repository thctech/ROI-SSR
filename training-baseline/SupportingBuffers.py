#******************************************************* SUPPORTING LIBRARIES
import os;
import re;
import time;
import sys;
import gc;
import numpy as np;

import SupportingTools.SupportingTools as sp;
# import VisualInterface.VisualInterface as vi; # Unused in DataProcessing & CrossValidation, enable only for GUI visualization

#******************************************************* SUPPORTING BUFFERS
mainFolder = ".";

dataFolder = sp.pathJoin(mainFolder, "Data");

# Original Input Data
templateFolder = sp.pathJoin(dataFolder, "Template");
templatePelvicBoneMuscleFolder = sp.pathJoin(templateFolder, "PelvisBonesMuscles");
processedBoneFolder = sp.pathJoin(dataFolder, "ProcessedPelvicBones");
subjectIDFilePath = sp.pathJoin(dataFolder, "SubjectIDs.txt");

# Output Folder for New Run
RUN_NAME = "NewRun";
outputFolder = sp.pathJoin(dataFolder, RUN_NAME);
debugFolder = sp.pathJoin(outputFolder, "Debugs");
personalizedStructureFolder = sp.pathJoin(outputFolder, "PersonalizedStructures");
normalizedStructureFolder = sp.pathJoin(outputFolder, "NormalizedStructures");

crossValidationFolder = sp.pathJoin(outputFolder, "CrossValidation");
trainTestSplitFolder = sp.pathJoin(crossValidationFolder, "TrainTestSplits");
globalBasedCrossValidationFolder = sp.pathJoin(crossValidationFolder, "GlobalBased");
roiBasedCrossValidationFolder = sp.pathJoin(crossValidationFolder, "ROIBased");

# Ensure all output directories exist
for folderPath in [
    outputFolder,
    debugFolder,
    personalizedStructureFolder,
    normalizedStructureFolder,
    crossValidationFolder,
    trainTestSplitFolder,
    sp.pathJoin(globalBasedCrossValidationFolder, "StatisticalShapeRegression", "ValidationErrors"),
    sp.pathJoin(roiBasedCrossValidationFolder, "StatisticalShapeRegression", "ValidationErrors")
]:
    os.makedirs(folderPath, exist_ok=True)
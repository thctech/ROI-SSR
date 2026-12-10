#********************************************************************************************************************************************#
#******************************************************* SUPPORTING LIBRARIES
#********************************************************************************************************************************************#
import os;
import pandas as pd;
from pathlib import Path;
import numpy as np;
import csv;
import random;
import sys;
import colorsys;
import glob;

import trimesh;
import pymeshlab;

from scipy.spatial import KDTree;
from scipy.spatial.distance import directed_hausdorff

import xml.etree.ElementTree as ET;
from collections import defaultdict;

#********************************************************************************************************************************************#
#******************************************************* GENERAL SUPPORTING TOOLS
#********************************************************************************************************************************************#
def readListOfStrings(inFilePath):
    try:
        with open(inFilePath, 'r', encoding='utf-16') as file:
            return [line.strip() for line in file.readlines()]
    except UnicodeError:
        # Try reading with a fallback encoding
        try:
            with open(inFilePath, 'r', encoding='latin1') as file:
                return [line.strip() for line in file.readlines()]
        except Exception as e:
            print(f"Error reading file with fallback encoding: {e}")
            return []
    except FileNotFoundError:
        print(f"Error: The file '{inFilePath}' does not exist.")
        return []
    except Exception as e:
        print(f"Error reading file: {e}")
        return []
def saveStringListToFile(inFilePath, inStringList):
    with open(inFilePath, "w", encoding="utf-8") as fileHandle:
        for item in inStringList:
            fileHandle.write(f"{item}\n")
def fileExists(filePath):
    return Path(filePath).is_file()
def readMatrixFromCSVFile(inFilePath, inDelimeter=','):
    dataBuffer = pd.read_csv(inFilePath, header=None, delimiter=inDelimeter);
    return dataBuffer.to_numpy();
def readIndicesFromCSVFile(inFilePath, inDelimeter=','):
    dataBuffer = readMatrixFromCSVFile(inFilePath);
    return dataBuffer.flatten();
def trainValidTestSplits(inFulList, inTrainPercentage, inValidPercentage, inTestPercentage, inSeed=None):
    if abs(inTrainPercentage + inValidPercentage + inTestPercentage - 1.0) > 1e-8:
        raise ValueError("Percentages must sum to 1.0")

    inFulList = list(inFulList)
    if inSeed is not None:
        random.seed(inSeed)
    random.shuffle(inFulList)

    totalCount = len(inFulList)
    trainCount = int(totalCount * inTrainPercentage)
    validCount = int(totalCount * inValidPercentage)

    trainList = inFulList[:trainCount]
    validList = inFulList[trainCount:trainCount + validCount]
    testList = inFulList[trainCount + validCount:]

    return trainList, validList, testList
def printProgressBar(inCurrentStep, inTotalSteps, inBarLength=40, inPrefix='', inSuffix=''):
    if inTotalSteps == 0:
        return

    progressRatio = inCurrentStep / inTotalSteps
    filledLength = int(inBarLength * progressRatio)
    bar = '=' * filledLength + '-' * (inBarLength - filledLength)
    percent = progressRatio * 100

    sys.stdout.write(
        f'\r{inPrefix}[{bar}] {percent:6.2f}% ({inCurrentStep}/{inTotalSteps}) {inSuffix}'
    )
    sys.stdout.flush()

    if inCurrentStep >= inTotalSteps:
        sys.stdout.write('\n');
def readIndexListsFromTxt(inTxtFilePath):
    indexLists = []

    with open(inTxtFilePath, 'r') as file:
        for line in file:
            strippedLine = line.strip()
            if not strippedLine:
                continue
            intList = [int(value) for value in strippedLine.split()]
            indexLists.append(intList)

    return indexLists
def hasValidData(inData):
    # Checking if data is none
    if inData is None: return False

    # Try to get the len of the data return false if cannot get the len
    try: return len(inData) > 0
    except TypeError: return False
def saveMatrixToCSVFile(inFilePath, inMatrix):
    df = pd.DataFrame(inMatrix);
    df.to_csv(inFilePath, header=False, index=False);
def saveVectorXiToCSVFile(inFilePath, inVectorXi):
    # Ensure all values in the vector are integers
    intVector = [int(value) for value in inVectorXi]
    
    with open(inFilePath, mode='w', newline='') as file:
        writer = csv.writer(file);
        writer.writerow(intVector);
def getFilesWithExtension(folderPath, extension):
    extension = extension.lower()
    return [
        os.path.join(folderPath, f)
        for f in os.listdir(folderPath)
        if f.lower().endswith(extension)
    ]
def getFileNamesWithExtension(folderPath, extension):
    extension = extension.lower()
    return [
        f
        for f in os.listdir(folderPath)
        if f.lower().endswith(extension)
    ]
def saveCompressedArray(inFilePath="data.npz", inArrayData=None, arrayKey="array"):
    if inArrayData is None:
        raise ValueError("arrayData cannot be None");
    np.savez_compressed(inFilePath, **{arrayKey: inArrayData})
def loadCompressedArray(fileName, arrayKey="array"):
    loadedData = np.load(fileName)
    return loadedData[arrayKey]
def getRainbowColor(idx, total):
    """
    Map index -> RGB color (rainbow)

    idx   : index (0 → total-1)
    total : total number of colors

    return: (r, g, b) in [0, 1]
    """

    if total <= 1:
        return (1.0, 0.0, 0.0)  # fallback: red

    # Normalize to [0,1]
    t = idx / (total - 1)

    # Map to hue (0 → 0.8 gives full rainbow without looping back to red)
    hue = 0.8 * t

    # Full saturation and value
    r, g, b = colorsys.hsv_to_rgb(hue, 1.0, 1.0)

    return (r, g, b)
def findFilePathWithInfo(inFolder, inInfo="*"):
    """
    Find the first file in a folder whose name starts with the given prefix.

    Parameters
    ----------
    folder : str
        Folder to search in.
    prefix : str
        Filename prefix (default: "1_").

    Returns
    -------
    str or None
        Full path of the first matching file, or None if not found.
    """
    pattern = os.path.join(inFolder, f"{inInfo}")
    matches = glob.glob(pattern)

    # Keep only files
    matches = [f for f in matches if os.path.isfile(f)]

    return matches[0] if matches else None
def pathJoin(*parts):
    return os.path.join(*parts)

#********************************************************************************************************************************************#
#******************************************************* POINT CLOUD PROCESSING TOOLS
#********************************************************************************************************************************************#
def readPointsFromPPFile(inFilePath):
    tree = ET.parse(inFilePath);
    root = tree.getroot();

    coordinates = [];
    for point_elem in root.findall(".//point"):
        x = float(point_elem.get("x"));
        y = float(point_elem.get("y"));
        z = float(point_elem.get("z"));
        coordinates.append((x, y, z));
    
    coordinates = np.array(coordinates);
    return coordinates
def estimateRigidSVDTransform(inSourcePoints, inTargetPoints):
    # Buffer
    sourcePoints = np.array(inSourcePoints);
    targetPoints = np.array(inTargetPoints);
    
    # Compute centroids of source and target points
    sourceCentroid = np.mean(sourcePoints, axis=0);
    targetCentroid = np.mean(targetPoints, axis=0);

    # Center the points around the centroids
    sourceCenter = sourcePoints - sourceCentroid;
    targetCenter = targetPoints - targetCentroid;

    # Compute the cross-covariance matrix
    H = np.dot(sourceCenter.T, targetCenter);

    # Compute the Singular Value Decomposition (SVD)
    U, S, Vt = np.linalg.svd(H);

    # Compute rotation matrix R
    R = np.dot(Vt.T, U.T);

    # Ensure a right-handed coordinate system
    if np.linalg.det(R) < 0:
       Vt[2,:] *= -1;
       R = np.dot(Vt.T, U.T);

    # Compute translation vector t
    t = targetCentroid.T - np.dot(R, sourceCentroid.T);

    # Construct the transformation matrix
    transformMatrix = np.identity(4);
    transformMatrix[:3, :3] = R;
    transformMatrix[:3, 3] = t;
    return transformMatrix;
def estimateAffineTransform3D(sourcePoints, targetPoints):
    """
    Estimate affine transform:
        target = A * source + b

    Parameters
    ----------
    sourcePoints : (N,3) numpy array
        Source 3D points

    targetPoints : (N,3) numpy array
        Target 3D points

    Returns
    -------
    transform : (4,4) numpy array
        Homogeneous affine transformation matrix
    """

    sourcePoints = np.asarray(sourcePoints)
    targetPoints = np.asarray(targetPoints)

    assert sourcePoints.shape == targetPoints.shape
    assert sourcePoints.shape[1] == 3

    N = sourcePoints.shape[0]

    # Add homogeneous coordinate
    X = np.hstack([
        sourcePoints,
        np.ones((N,1))
    ])

    # Solve:
    # X * M = target
    #
    # M =
    # [ a b c ]
    # [ d e f ]
    # [ g h i ]
    # [ tx ty tz ]

    M, _, _, _ = np.linalg.lstsq(
        X,
        targetPoints,
        rcond=None
    )

    # Convert to 4x4 matrix
    affine = np.eye(4)

    affine[:3,:3] = M[:3,:].T
    affine[:3,3] = M[3,:]


    return affine
def transform3DPoints(inPoints, inTransformMatrix):
    # Convert points to homogeneous coordinates
    numPoints = inPoints.shape[0];
    homogeneousPoints = np.hstack((inPoints, np.ones((numPoints, 1))));
    
    # Apply the transformation matrix to the points
    transformedHomogeneousPoints = np.dot(homogeneousPoints, inTransformMatrix.T);
    
    # Convert back to 3-D coordinates
    transformedPoints = transformedHomogeneousPoints[:, :3] / transformedHomogeneousPoints[:, 3][:, np.newaxis];
    return transformedPoints;
def estimateNearestIndicesKDTreeBased(inSourcePoints, inTargetPoints, inThreshold=1e-6):
    # Prepare buffers
    sourcePoints = np.array(inSourcePoints);
    targetPoints = np.array(inTargetPoints);

    # Create a KD-tree for the body vertices
    targetPointTree = KDTree(targetPoints);
    
    # Find the distances from each head vertex to the nearest body vertex
    distances, indices = targetPointTree.query(sourcePoints);
    
    # Return buffer
    return indices;
def savePointsToPly(inPLYFilePath, inPoints):
    inPoints = np.asarray(inPoints, float)
    pc = trimesh.points.PointCloud(inPoints)
    pc.export(inPLYFilePath)
def projectPointsToPoints(inFromPoints, inToPoints):
    tree = KDTree(inToPoints);
    distances, indices = tree.query(inFromPoints);
    nearest_points = [inToPoints[i] for i in indices];
    return np.array(nearest_points);
def estimateTransMatrixFromPointToPoint(inFromPoint, inToPoint): 
    t = np.array(inToPoint) - np.array(inFromPoint);
    M = np.eye(4);
    M[:3, 3] = t;
    return M;
def computePointDistances(inAPoints, inBPoints):
    if inAPoints.shape != inBPoints.shape:
        raise ValueError("Meshes must have the same shape")

    # Euclidean distance for each corresponding vertex
    distances = np.linalg.norm(inAPoints - inBPoints, axis=1)
    return distances
def computePointNearestDistances(inAPoints, inBPoints):
    """
    Compute nearest neighbor distances from A to B using KD-Tree.

    Returns:
        distances (np.ndarray): Shape (N,)
    """
    if inAPoints.ndim != 2 or inBPoints.ndim != 2:
        raise ValueError("Input arrays must be 2D (N, D) and (M, D)")
    
    if inAPoints.shape[1] != inBPoints.shape[1]:
        raise ValueError("Point dimensions must match")

    tree = KDTree(inBPoints)
    distances, _ = tree.query(inAPoints, k=1)

    return distances

#********************************************************************************************************************************************#
#******************************************************* MESH PROCESSING TOOLS
#********************************************************************************************************************************************#
def readMesh(inFilePath, isProcessedMesh = False):
    mesh = trimesh.load_mesh(inFilePath, process=isProcessedMesh);
    return mesh;
def cloneMesh(inTrimesh):
    return trimesh.Trimesh(inTrimesh.vertices, inTrimesh.faces, process=False);
def transformMesh(inTriMesh, inTransformMatrix):
    inVertices = inTriMesh.vertices;
    transform = np.array(inTransformMatrix);
    transVertices = transform3DPoints(inVertices, transform);
    transFaces = inTriMesh.faces;
    transMesh = trimesh.Trimesh(vertices=transVertices, faces=transFaces, process=False);
    return transMesh;
def trimeshToMeshSet(meshInTrimesh):
    # Getting the vertices and faces
    vertices = np.asarray(meshInTrimesh.vertices);
    faces = np.asarray(meshInTrimesh.faces);

    # Create a pymeshlab Mesh
    mesh = pymeshlab.Mesh(vertex_matrix=vertices, face_matrix=faces);

    # Create a MeshSet and add the mesh
    ms = pymeshlab.MeshSet();
    ms.add_mesh(mesh);
    
    return ms;
def meshSetToTrimesh(meshInPyMeshLab):
   mesh = meshInPyMeshLab.current_mesh();
   vertices = np.asarray(mesh.vertex_matrix());
   faces = np.asarray(mesh.face_matrix());    
   outTrimesh = trimesh.Trimesh(vertices=vertices, faces=faces);    
   return outTrimesh;
def isotropicRemeshToTargetEdgeLength(mesh, targetLen = 0.01):
    bbox = mesh.bounding_box;
    bbox_diagonal = np.linalg.norm(bbox.extents);
    targetLengthPercentage = (targetLen / bbox_diagonal) * 100;
    ms = trimeshToMeshSet(mesh);
    ms.meshing_isotropic_explicit_remeshing(targetlen = pymeshlab.Percentage(targetLengthPercentage));
    outMesh = meshSetToTrimesh(ms);
    return outMesh;
def computeBarycentricCoordinates(inTriMesh, inPoints):
    """
    Compute the barycentric coordinates of points with respect to the triangles in a 3D mesh.

    Parameters:
    mesh (trimesh.Trimesh): The input 3D mesh.
    points (np.ndarray): An array of shape (n, 3) representing the 3D points.

    Returns:
    list of np.ndarray: A list of barycentric coordinates for each point.
    """
    barycentricCoords = [];

    # Find the nearest points on the surface and the corresponding face indices
    nearestPoints, nearestDistances, nearestFaceIndices = inTriMesh.nearest.on_surface(inPoints);

    for point, face_index in zip(inPoints, nearestFaceIndices):
        face_vertices = inTriMesh.vertices[inTriMesh.faces[face_index]];

        # Compute barycentric coordinates for the point with respect to the closest face
        A, B, C = face_vertices;
        AB = B - A;
        AC = C - A;
        AP = point - A;

        areaABC = np.linalg.norm(np.cross(AB, AC));
        areaPBC = np.linalg.norm(np.cross(B - point, C - point));
        areaPCA = np.linalg.norm(np.cross(C - point, A - point));

        u = areaPBC / areaABC;
        v = areaPCA / areaABC;
        w = 1 - u - v;

        barycentricCoords.append(np.array([u, v, w]));

    return np.array(barycentricCoords), np.array(nearestFaceIndices);
def reconstructLandmarksFromBarycentric(mesh: trimesh.Trimesh, baryIndices: np.ndarray, baryCoords: np.ndarray) -> np.ndarray:
    if baryIndices.shape[0] != baryCoords.shape[0]:
        raise ValueError("triIndices and baryCoords must have the same number of entries.")

    # Get the triangles from the mesh
    tris = mesh.triangles[baryIndices]  # shape (n, 3, 3)

    # Unpack vertices: V = w1*V0 + w2*V1 + w3*V2
    v0 = tris[:, 0, :]  # (n, 3)
    v1 = tris[:, 1, :]
    v2 = tris[:, 2, :]

    w1 = baryCoords[:, 0][:, np.newaxis]
    w2 = baryCoords[:, 1][:, np.newaxis]
    w3 = baryCoords[:, 2][:, np.newaxis]

    points = w1 * v0 + w2 * v1 + w3 * v2  # (n, 3)
    return points
def cleanTrimesh(outMesh):
    if hasattr(outMesh, 'nondegenerate_faces'):
        outMesh.update_faces(outMesh.nondegenerate_faces())
    elif hasattr(outMesh, 'remove_degenerate_faces'):
        outMesh.remove_degenerate_faces()

    if hasattr(outMesh, 'unique_faces'):
        outMesh.update_faces(outMesh.unique_faces())
    elif hasattr(outMesh, 'remove_duplicate_faces'):
        outMesh.remove_duplicate_faces()

    if hasattr(outMesh, 'remove_unreferenced_vertices'):
        outMesh.remove_unreferenced_vertices()
    if hasattr(outMesh, 'merge_vertices'):
        outMesh.merge_vertices()
    if hasattr(outMesh, 'fix_normals'):
        outMesh.fix_normals()
    return outMesh

def fixMesh(inMesh):
    # Create processed mesh
    outMesh = trimesh.Trimesh(
        vertices=inMesh.vertices,
        faces=inMesh.faces,
        process=True
    )
    return cleanTrimesh(outMesh)

def fixMeshWithLargestKeeping(inMesh):
    # Create processed mesh
    outMesh = trimesh.Trimesh(
        vertices=inMesh.vertices,
        faces=inMesh.faces,
        process=True
    )
    cleanTrimesh(outMesh)

    # Keep largest connected component
    components = outMesh.split(only_watertight=False)

    if len(components) > 1:
        # Select component with largest surface area
        outMesh = max(components, key=lambda m: m.area)

    # Clean again after splitting
    return cleanTrimesh(outMesh)
def removeOverlappingRegions(inMesh, inRadius=1e-5, inKeep='first'):
    """
    Remove overlapping vertices in a mesh based on spatial proximity.

    Parameters:
        mesh   : trimesh.Trimesh
        radius : float
            Distance threshold to consider vertices overlapping
        keep   : str
            'first' -> keep first vertex, remove neighbors
            'random' -> randomly keep one per cluster

    Returns:
        cleaned_mesh : trimesh.Trimesh
    """

    vertices = inMesh.vertices
    faces = inMesh.faces

    # Build KDTree
    tree = KDTree(vertices)

    # Find close vertex pairs
    pairs = tree.query_pairs(r=inRadius)

    # Union-Find (to group clusters)
    parent = np.arange(len(vertices))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        pa, pb = find(a), find(b)
        if pa != pb:
            parent[pb] = pa

    # Group overlapping vertices
    for i, j in pairs:
        union(i, j)

    # Collect clusters
    clusters = {}
    for i in range(len(vertices)):
        root = find(i)
        clusters.setdefault(root, []).append(i)

    # Decide which vertices to keep
    keep_mask = np.zeros(len(vertices), dtype=bool)

    for cluster in clusters.values():
        if inKeep == 'first':
            keep_mask[cluster[0]] = True
        elif inKeep == 'random':
            keep_mask[np.random.choice(cluster)] = True

    # Ensure isolated vertices are kept
    isolated = set(range(len(vertices))) - set([i for pair in pairs for i in pair])
    for i in isolated:
        keep_mask[i] = True

    # Build new mesh
    new_vertices = vertices[keep_mask]

    # Mapping old -> new indices
    index_map = -np.ones(len(vertices), dtype=int)
    index_map[keep_mask] = np.arange(len(new_vertices))

    # Rebuild faces
    new_faces = index_map[faces]

    # Remove invalid faces
    valid = np.all(new_faces >= 0, axis=1)
    new_faces = new_faces[valid]

    # Remove degenerate faces
    nondeg = np.logical_and.reduce([
        new_faces[:, 0] != new_faces[:, 1],
        new_faces[:, 1] != new_faces[:, 2],
        new_faces[:, 0] != new_faces[:, 2]
    ])
    new_faces = new_faces[nondeg]

    cleaned_mesh = trimesh.Trimesh(vertices=new_vertices, faces=new_faces, process=True)

    return cleaned_mesh
def saveMeshToPLY(filePath, mesh, process=False):
    try:
        mesh.export(filePath, file_type='ply')  # Export the mesh as PLY
    except Exception as e:
        print(f"Error saving mesh to PLY file: {e}")
def estimate3DConvexHull(inPointCloud):
    cloudMesh = trimesh.Trimesh(vertices=inPointCloud, faces=[]);
    return cloudMesh.convex_hull;
def estimateNearestPointsFromPoints(inSourcePoints, inTargetPoints):
    tree = KDTree(inTargetPoints);
    distances, indices = tree.query(inSourcePoints);
    nearestPoints = inTargetPoints[indices];
    return nearestPoints;
def formMesh(inVertices, inFacets, inProcess = False):
    # Checking the vertices and faces
    if (len(inVertices.flatten()) == 0):
        print("formTriMesh:: The inVertices are empty."); return None;
    if (len(inFacets.flatten()) == 0):
        print("formTriMesh:: The inFaces are empty."); return None;
    
    # Forming the mesh
    mesh = trimesh.Trimesh(inVertices, inFacets, process=inProcess);
    return mesh;
def poissonDiskSampleMesh(input_mesh, sample_num=100000):
    # Create a MeshSet
    ms = pymeshlab.MeshSet()

    # Load the mesh from the trimesh object
    ms.add_mesh(pymeshlab.Mesh(input_mesh.vertices, input_mesh.faces))

    # Perform Poisson disk sampling
    ms.generate_sampling_poisson_disk(samplenum=sample_num)

    # Retrieve the sampled mesh
    sampled_mesh = ms.current_mesh()

    # Convert the sampled mesh vertices to a Nx3 numpy array
    sampled_vertices = sampled_mesh.vertex_matrix()

    return sampled_vertices
def poissonDiskSampleMeshWithNormals(input_mesh,
                                     sample_num=100000,
                                     face_dist_thresh=1e-3,
                                     normal_parallel_thresh=0.8,
                                     k_neighbors=20):
    """
    Poisson disk sampling with normals + removal of points from nearby different faces

    Parameters
    ----------
    input_mesh : trimesh.Trimesh
    sample_num : int
    face_dist_thresh : float
        Distance threshold to consider two faces "too close"
    normal_parallel_thresh : float
        |dot(n1,n2)| < threshold → considered different faces
    k_neighbors : int
        Number of neighbors for local analysis

    Returns
    -------
    points  : (N, 3)
    normals : (N, 3)
    """

    # -----------------------------
    # 1. PyMeshLab setup
    # -----------------------------
    ms = pymeshlab.MeshSet()

    ms.add_mesh(
        pymeshlab.Mesh(input_mesh.vertices, input_mesh.faces),
        "original"
    )

    # Compute vertex normals on original mesh
    ms.compute_normal_per_vertex()

    # -----------------------------
    # 2. Poisson disk sampling
    # -----------------------------
    ms.generate_sampling_poisson_disk(samplenum=sample_num)

    # Transfer normals to sampled points
    ms.transfer_attributes_per_vertex(
        sourcemesh=0,
        targetmesh=1,
        normaltransfer=True
    )

    sampled_mesh = ms.mesh(1)

    points = sampled_mesh.vertex_matrix()
    normals = sampled_mesh.vertex_normal_matrix()

    # -----------------------------
    # 3. Normalize normals safely
    # -----------------------------
    norm = np.linalg.norm(normals, axis=1, keepdims=True)
    norm[norm == 0] = 1
    normals = normals / norm

    # -----------------------------
    # 4. Build KDTree
    # -----------------------------
    tree = KDTree(points)
    _, nn_idx = tree.query(points, k=k_neighbors)

    keep_mask = np.ones(len(points), dtype=bool)

    # -----------------------------
    # 5. Face-aware filtering
    # -----------------------------
    for i in range(len(points)):
        if not keep_mask[i]:
            continue

        for j in nn_idx[i][1:]:  # skip itself
            if not keep_mask[j]:
                continue

            dist = np.linalg.norm(points[i] - points[j])

            # Only consider very close points
            if dist > face_dist_thresh:
                continue

            dot = np.dot(normals[i], normals[j])

            # If normals are NOT parallel → likely from different nearby faces
            if abs(dot) < normal_parallel_thresh:

                # --- Neighborhood consistency score ---
                ni = normals[nn_idx[i][1:]]
                nj = normals[nn_idx[j][1:]]

                score_i = np.mean(np.abs(ni @ normals[i]))
                score_j = np.mean(np.abs(nj @ normals[j]))

                # Remove the less consistent one
                if score_i < score_j:
                    keep_mask[i] = False
                else:
                    keep_mask[j] = False

    # -----------------------------
    # 6. Apply filtering
    # -----------------------------
    filtered_points = points[keep_mask]
    filtered_normals = normals[keep_mask]

    return filtered_points, filtered_normals
def surfaceReconstructionBallPivoting(points):
    # Create a MeshSet
    ms = pymeshlab.MeshSet()

    # Convert points to a PyMeshLab mesh
    ms.add_mesh(pymeshlab.Mesh(points))

    # Perform surface reconstruction using Ball Pivoting algorithm
    ms.generate_surface_reconstruction_ball_pivoting()

    # Retrieve the reconstructed mesh
    reconstructedMesh = ms.current_mesh()

    # Convert the reconstructed mesh back to a trimesh object
    reconstructedVertices = reconstructedMesh.vertex_matrix()
    reconstructedFaces = reconstructedMesh.face_matrix()
    reconstructedTrimesh = trimesh.Trimesh(vertices=reconstructedVertices, faces=reconstructedFaces)

    return reconstructedTrimesh
def surfaceReconstructionScreenedPoisson(inPoints, inNormals):
    """
    points  : (N, 3)
    normals : (N, 3)
    """
    # Getting buffers
    points = inPoints;
    normals = inNormals;

    # Safety check
    assert points.shape == normals.shape, "Points and normals must have same shape"
    ms = pymeshlab.MeshSet()

    # Create mesh with vertices + normals
    mesh = pymeshlab.Mesh(vertex_matrix=points, v_normals_matrix=normals)
    ms.add_mesh(mesh, "point_cloud")

    # (Optional but recommended) Normalize normals
    normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)

    # (Optional) Remove invalid normals
    ms.compute_selection_by_condition_per_vertex(
        condselect='(nx==0.0) && (ny==0.0) && (nz==0.0)'
    )
    ms.delete_selected_vertices()

    # Run Screened Poisson
    ms.generate_surface_reconstruction_screened_poisson(
        depth=10,        # resolution (increase for more detail)
        preclean=True
    )

    # Get reconstructed mesh
    reconstructed = ms.current_mesh()
    vertices = reconstructed.vertex_matrix()
    faces = reconstructed.face_matrix()

    return trimesh.Trimesh(vertices=vertices, faces=faces)
def computeCenterToVertexNormals(mesh):
    center = mesh.vertices.mean(axis=0)  # mesh center
    directions = mesh.vertices - center  # direction vectors to each vertex
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    normals = directions / norms  # normalize to unit vectors
    return normals
def closeHolesWithMeshLab(inMesh, inMaxHoleSize = 10):
    meshSet = trimeshToMeshSet(inMesh);
    meshSet.meshing_close_holes(maxholesize = inMaxHoleSize, newfaceselected = False, selfintersection = False)
    return meshSetToTrimesh(meshSet);
def generateShapeFromMesh(inMesh, inNumRemeshes = 4, inTargetEdgeLength = 0.001):
    # Estimate the convex hull of the pelvis
    print("\t\t Estimate convex hull ...");
    meshConvexHull = estimate3DConvexHull(inMesh.vertices);

    # Resample the convex hull
    print("\t\t Resample the convex hull ...");
    remeshedConvexHull = isotropicRemeshToTargetEdgeLength(meshConvexHull, inTargetEdgeLength);

    # Project remeshed pelvis convex hull onto the pelvis mesh
    print("\t\t Project remeshed pelvis convex hull onto the pelvis mesh ...");
    projectedConvexHullVertices = estimateNearestPointsFromPoints(remeshedConvexHull.vertices, inMesh.vertices);
    projectedConvexHull = formMesh(projectedConvexHullVertices, remeshedConvexHull.faces);

    # Repeat of remeshing and projecting
    for i in range(inNumRemeshes):
        # Isotropic remesh and project
        print("\t\t Resample the convex hull ...");
        remeshedProjectedConvexHull = isotropicRemeshToTargetEdgeLength(projectedConvexHull, inTargetEdgeLength);
        projectedConvexHullVertices = estimateNearestPointsFromPoints(remeshedConvexHull.vertices, remeshedProjectedConvexHull.vertices);
        projectedConvexHull = formMesh(projectedConvexHullVertices, remeshedConvexHull.faces);
    
    # Isotropic remesh the final time
    print("\t\t Isotropic remesh the final time ...");
    shape = isotropicRemeshToTargetEdgeLength(projectedConvexHull, inTargetEdgeLength);

    # Sample the shape
    print("\t\t Sample the shape ...");
    pelvisShapeSamples = poissonDiskSampleMesh(shape, 100000);

    # Surface reconstruct the shape
    print("\t\t Surface reconstruct the shape ...");
    reconPelvisShape = surfaceReconstructionBallPivoting(pelvisShapeSamples);

    # Fix the normals of the shape
    print("\t\t Fix the normals of the shape ...");
    newNormals = computeCenterToVertexNormals(reconPelvisShape);
    reconPelvisShape.vertex_normals = newNormals;

    # Close holes the mesh
    print("\t\t Close holes the mesh ...");
    reconPelvisShape = closeHolesWithMeshLab(reconPelvisShape, 30000);

    # Return the shape
    print("\t\t Return the shape ...");
    return reconPelvisShape;
def estimateMeshBoundingBox(inMesh):
    # Checking mesh
    if (inMesh.is_empty): return None;

    # Estimate bounding box
    boundingBox = inMesh.bounding_box;

    # Return buffer
    return boundingBox;
def repairNonManifoldEdges(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """
    Repairs a mesh by removing faces that contribute to non-manifold edges.
    
    In a well-formed closed manifold mesh, every edge should be shared by exactly 2 faces.
    This function identifies edges that are not shared by 2 faces and removes all faces
    incident to those edges.
    
    Parameters:
        mesh (trimesh.Trimesh): The input mesh that may have non-manifold edges.
    
    Returns:
        trimesh.Trimesh: A new mesh with faces causing non-manifold edges removed.
    """
    # Copy the faces for processing
    faces = mesh.faces.copy()
    
    # Build a mapping from each edge (as a sorted tuple of vertex indices) to a list of face indices.
    edge_face_map = defaultdict(list)
    for face_index, face in enumerate(faces):
        # Each triangular face has 3 edges.
        for i in range(3):
            # Get the edge as a sorted tuple (so that the edge (a, b) is the same as (b, a))
            a = face[i]
            b = face[(i + 1) % 3]
            edge = tuple(sorted((a, b)))
            edge_face_map[edge].append(face_index)
    
    # Identify faces that are incident to any non-manifold edge.
    problematic_faces = set()
    for edge, incident_faces in edge_face_map.items():
        # For a proper closed manifold, an edge should be incident to exactly 2 faces.
        if len(incident_faces) != 2:
            problematic_faces.update(incident_faces)
    
    # Determine indices of faces to keep.
    keep_faces = [i for i in range(len(faces)) if i not in problematic_faces]
    
    if not keep_faces:
        raise ValueError("All faces have been removed. The mesh is too non-manifold to repair using this method.")
    
    # Create a new face array for the repaired mesh.
    new_faces = faces[keep_faces]
    
    # Create a new mesh with the original vertices and the filtered faces.
    repaired_mesh = trimesh.Trimesh(vertices=mesh.vertices.copy(), faces=new_faces, process=False)
    
    # Optional cleanup: remove duplicate faces, remove unreferenced vertices, and fix normals.
    cleanTrimesh(repaired_mesh)
    
    return repaired_mesh
def reconstructPointsFromBaryCentric(inTriMesh, inBarycentricCoords, inFaceIndices):
    reconstructedPoints = [];

    for baryCoords, faceIndex in zip(inBarycentricCoords, inFaceIndices):
        face_vertices = inTriMesh.vertices[inTriMesh.faces[faceIndex]];
        A, B, C = face_vertices;
        u, v, w = baryCoords;
        point = u * A + v * B + w * C;
        reconstructedPoints.append(point);

    return np.array(reconstructedPoints)
def findMeshToMeshIntersections(inSamplingMesh, inTargetMesh):
    # Compute the centroid of the sampling mesh
    centroid = inSamplingMesh.centroid;

    # Get the vertices of the sampling mesh
    vertices = inSamplingMesh.vertices;

    # Compute ray directions from centroid to vertices
    directions = vertices - centroid;

    # Generate outbuffers as zeros but have the same dimension as the vertices
    outbuffers = np.zeros_like(vertices);

    # Perform ray-mesh intersection
    locations, index_ray, index_tri = inTargetMesh.ray.intersects_location(
        ray_origins=np.array([centroid] * len(vertices)), ray_directions=directions
    )

    # Replace the locations to the outBuffers according to the vertex indices of the intersections
    outbuffers[index_ray] = locations;

    # Check if some indices not having intersections, find the nearest points
    if len(locations) < len(vertices):
        missing_indices = set(range(len(vertices))) - set(index_ray);
        for idx in missing_indices:
            # Find the nearest point on the target mesh
            nearest_point = estimateNearestPointsFromPoints(vertices[idx], inTargetMesh.vertices);
            outbuffers[idx] = nearest_point;

    # Return the intersection points
    return outbuffers;
def computeMeshCentroid(inTrimesh):
    return inTrimesh.centroid;
def computeHausdorffDistance(inFromMesh: trimesh.Trimesh, inToMesh: trimesh.Trimesh, inNumSamples: int = 10000) -> float:
    # Sample points on each mesh surface
    fromPoints = inFromMesh.sample(inNumSamples)
    toPoints = inToMesh.sample(inNumSamples)
    
    # Compute directed Hausdorff distances
    fromToDistance = directed_hausdorff(fromPoints, toPoints)[0]
    toFromDistance = directed_hausdorff(toPoints, fromPoints)[0]
    
    # Hausdorff distance is the maximum of the two directed distances
    return max(fromToDistance, toFromDistance)
def computeMeanHausdorffDistance(inFromMesh: trimesh.Trimesh, inToMesh: trimesh.Trimesh, inNumSamples: int = 10000) -> float:
    # Sample points on each mesh surface
    fromPoints = inFromMesh.sample(inNumSamples)
    toPoints = inToMesh.sample(inNumSamples)
    
    # Build KD-trees for efficient nearest-neighbor search
    fromTree = KDTree(fromPoints)
    toTree = KDTree(toPoints)
    
    # Compute nearest neighbor distances in both directions
    fromToDists, _ = toTree.query(fromPoints)
    toFromDists, _ = fromTree.query(toPoints)
    
    # Mean Hausdorff distance is the average of both sets of distances
    meanDistance = (np.mean(fromToDists) + np.mean(toFromDists)) / 2.0
    
    return meanDistance
def computeRMSHausdorffDistance(inFromMesh, inToMesh, inNumSamples=10000):
    fromPoints = inFromMesh.sample(inNumSamples)
    toPoints = inToMesh.sample(inNumSamples)
    fromTree = KDTree(fromPoints)
    toTree = KDTree(toPoints)
    fromDists, _ = toTree.query(fromPoints)
    toDistances, _ = fromTree.query(toPoints)
    return np.sqrt((np.mean(fromDists**2) + np.mean(toDistances**2)) / 2.0)
def computeChamferDitance(mesh1: trimesh.Trimesh, mesh2: trimesh.Trimesh, num_samples: int = 10000, squared: bool = True):
    """
    Compute symmetric Chamfer Distance between two meshes.

    Parameters
    ----------
    mesh1 : trimesh.Trimesh
    mesh2 : trimesh.Trimesh
    num_samples : int
        Number of surface samples per mesh.
    squared : bool
        If True, return squared Chamfer Distance.
        If False, return standard Euclidean Chamfer Distance.

    Returns
    -------
    float
        Symmetric Chamfer Distance.
    """

    # Sample points on mesh surfaces
    pts1, _ = trimesh.sample.sample_surface(mesh1, num_samples)
    pts2, _ = trimesh.sample.sample_surface(mesh2, num_samples)

    # Build KD trees
    tree1 = KDTree(pts1)
    tree2 = KDTree(pts2)

    # Nearest neighbor distances
    d12, _ = tree2.query(pts1, k=1)
    d21, _ = tree1.query(pts2, k=1)

    if squared:
        cd = np.mean(d12**2) + np.mean(d21**2)
    else:
        cd = np.mean(d12) + np.mean(d21)

    return cd
def computeOneSidedHausdorffDistances(fromMesh: trimesh.Trimesh, toMesh: trimesh.Trimesh, numSamples: int = 10000) -> np.ndarray:
    # Sample points on both meshes
    fromPoints = fromMesh.sample(numSamples)
    toPoints = toMesh.sample(numSamples)
    
    # Build KD-tree for the target mesh
    toTree = KDTree(toPoints)
    
    # Compute nearest neighbor distances for each source point
    dists, _ = toTree.query(fromPoints)
    
    return dists
def computeMeanDirectedHausdorffDistance(fromMesh: trimesh.Trimesh, toMesh: trimesh.Trimesh, numSamples: int = 10000) -> float:
    # Sample points on both meshes
    fromPoints = fromMesh.sample(numSamples)
    toPoints = toMesh.sample(numSamples)
    
    # Build KD-tree for the target mesh
    toTree = KDTree(toPoints)
    
    # Compute nearest neighbor distances for each source point
    dists, _ = toTree.query(fromPoints)
    
    return np.mean(dists)
def computeRMSDirectedHausdorffDistance(fromMesh: trimesh.Trimesh, toMesh: trimesh.Trimesh, numSamples: int = 10000) -> float:
    # Sample points on both meshes
    fromPoints = fromMesh.sample(numSamples)
    toPoints = toMesh.sample(numSamples)
    
    # Build KD-tree for the target mesh
    toTree = KDTree(toPoints)
    
    # Compute nearest neighbor distances for each source point
    dists, _ = toTree.query(fromPoints)
    
    return np.sqrt(np.mean(dists**2))
def computeOneSideHausdorffDistance(fromMesh: trimesh.Trimesh, toMesh: trimesh.Trimesh, numSamples: int = 10000) -> float:
    # Sample points on both meshes
    fromPoints = fromMesh.sample(numSamples)
    toPoints = toMesh.sample(numSamples)
    
    # Build KD-tree for the target mesh
    toTree = KDTree(toPoints)
    
    # Compute nearest neighbor distances for each source point
    dists, _ = toTree.query(fromPoints)
    
    return np.max(dists);
def computVertexDistances(inMeshA, inMeshB):
    if inMeshA.vertices.shape != inMeshB.vertices.shape:
        raise ValueError("Meshes must have the same shape")

    # Euclidean distance for each corresponding vertex
    distances = np.linalg.norm(inMeshA.vertices - inMeshB.vertices, axis=1)
    return distances
def concatenateMeshes(meshList):
    """
    Concatenate a list of trimesh.Trimesh objects into a single mesh.

    Parameters:
        meshList (list): List of trimesh.Trimesh objects

    Returns:
        trimesh.Trimesh: A single merged mesh
    """
    if not meshList:
        raise ValueError("meshList is empty")

    # Ensure all items are valid meshes
    validMeshes = [m for m in meshList if isinstance(m, trimesh.Trimesh)]

    if not validMeshes:
        raise ValueError("No valid trimesh.Trimesh objects found")

    # Concatenate meshes
    combinedMesh = trimesh.util.concatenate(validMeshes)

    return combinedMesh
def transferFaceIndicesToOtherMesh(sourceFaceIndices, sourceMesh, targetMesh):
    # Compute the vertex mapping
    sourceVertexIndicesOnTargetMesh = estimateNearestIndicesKDTreeBased(sourceMesh.vertices, targetMesh.vertices);

    # Replace vertex indices on from mesh triangles
    sourceFaces = sourceMesh.faces[sourceFaceIndices];
    for i, face in enumerate(sourceFaces):
        face[0] = sourceVertexIndicesOnTargetMesh[face[0]];
        face[1] = sourceVertexIndicesOnTargetMesh[face[1]];
        face[2] = sourceVertexIndicesOnTargetMesh[face[2]];
        sourceFaces[i] = face;

    # Build the kdtree of the target faces
    targetFaceKDTree = KDTree(targetMesh.faces);

    # Query the point indices
    distanceBuffer, outFaceIndices = targetFaceKDTree.query(sourceFaces);

    # Return the outFaceIndices
    return outFaceIndices;

#********************************************************************************************************************************************#
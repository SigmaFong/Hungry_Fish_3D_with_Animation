#define GLM_ENABLE_EXPERIMENTAL
#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <stb_image.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include "glm/ext/matrix_float4x4.hpp"
#include <glm/gtx/quaternion.hpp>

#include <learnopengl/shader_m.h>
#include <learnopengl/camera.h>
#include <learnopengl/filesystem.h>
#include <learnopengl/mesh.h>
#include <learnopengl/shader.h>
#include <learnopengl/animdata.h>
#include <learnopengl/assimp_glm_helpers.h>
// #include <learnopengl/animator.h>
// #include <learnopengl/animation.h>

#include <assimp/anim.h>
#include <assimp/Importer.hpp>
#include <assimp/postprocess.h>
#include <assimp/scene.h>

#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

// ==============================================
// Global Config
// ==============================================
const unsigned int SCR_WIDTH = 800;
const unsigned int SCR_HEIGHT = 600;
const unsigned int GENERATE_FISH = 100;
const float CATCH_RADIUS = 1.2f;
const string MODEL_FISH_PATH = FileSystem::getPath("src/assignment/assignment_4/low_poly_fish.glb");

struct Fish {
    glm::vec3 position;
    glm::vec3 spawnCenter;
    glm::vec3 target;
    float speed;
};
struct BoneInfo{
    glm::mat4 offsetMatrix;   // transform from mesh space to bone space (inverse bind)
    glm::mat4 finalTransform; // transform to send to shader
    BoneInfo() : offsetMatrix(1.0f), finalTransform(1.0f) {}
};

// ==============================================
// Utility Functions
// ==============================================
unsigned int loadTexture(const char *path);
unsigned int loadCubemap(vector<std::string> faces);

// ==============================================
// Model
// ==============================================
class Model {
public:
    std::vector<Mesh> meshes;
    std::map<std::string, unsigned int> boneMapping; // name -> index
    std::vector<BoneInfo> boneInfo;
    unsigned int numBones = 0;
    glm::mat4 globalInverseTransform;
    const aiScene *scene = nullptr;

    const aiAnimation *animation = nullptr;
    double ticksPerSecond = 25.0;
    double durationTicks = 0.0;

    bool init(const std::string& path) {
        loadModel(path);
        return true;
    };

    void draw(Shader& shader){
        for (unsigned int i = 0; i < meshes.size(); i++)
        {
            shader.use();
            meshes[i].Draw(shader);
        }
    }

    void UpdateAnimation(float timeInSeconds)
    {
        if (!animation)
            return;
        double timeInTicks = timeInSeconds * ticksPerSecond;
        double animTime = fmod(timeInTicks, durationTicks);

        ReadNodeHeirarchy(animTime, scene->mRootNode, glm::mat4(1.0f));
    }

    void GetBoneMatrices(std::vector<glm::mat4> &out)
    {
        out.resize(numBones);
        for (unsigned int i = 0; i < numBones; ++i)
        {
            out[i] = boneInfo[i].finalTransform;
        }
    }


private:
    void loadModel(const std::string& path) {
        Assimp::Importer importer;
        scene = importer.ReadFile(
            path, aiProcess_Triangulate | aiProcess_FlipUVs |
            aiProcess_GenNormals | aiProcess_CalcTangentSpace);

        if (!scene || scene->mFlags & AI_SCENE_FLAGS_INCOMPLETE || !scene->mRootNode) {
            std::cout << "ERROR::ASSIMP:: " << importer.GetErrorString() << std::endl;
            return;
        }

        globalInverseTransform = glm::inverse(AiToGlm(scene->mRootNode->mTransformation));

        // store animation (first one)
        if (scene->mNumAnimations > 0)
        {
            std::cout << "animation count : " << scene->mNumAnimations << std::endl;
            animation = scene->mAnimations[0];
            durationTicks = (double)animation->mDuration;
            ticksPerSecond = (animation->mTicksPerSecond != 0.0) ? animation->mTicksPerSecond : 25.0;
            std::cout << "Animation loaded: duration=" << durationTicks << " ticks, tps=" << ticksPerSecond << std::endl;
        }
        else
        {
            animation = nullptr;
        }

        std::string directory = path.substr(0, path.find_last_of('/'));
        processNode(scene->mRootNode, scene, directory, path);
    }

    void processNode(aiNode* node, const aiScene* scene, const std::string& directory, const std::string& path) {
        // process meshes
        for (unsigned int i = 0; i < node->mNumMeshes; i++) {
            aiMesh* mesh = scene->mMeshes[node->mMeshes[i]];
            meshes.push_back(processMesh(mesh, scene, directory, path));
        }

        // then process children
        for (unsigned int i = 0; i < node->mNumChildren; i++) {
            processNode(node->mChildren[i], scene, directory, path);
        }
    }

    std::vector<Texture> loadMaterialTextures( const aiScene *scene, aiMaterial *mat, const std::string &directory,  std::vector<Texture> &local_textures_loaded, const std::string &modelPath)
    {
        std::vector<Texture> textures;

        //std::cout << "Total embedded textures in scene: " << scene->mNumTextures << std::endl;

        for (int typeInt = aiTextureType_NONE; typeInt <= aiTextureType_UNKNOWN; ++typeInt)
        {
            aiTextureType type = static_cast<aiTextureType>(typeInt);
            unsigned int count = mat->GetTextureCount(type);
            if (count == 0)
                continue;

            //std::cout << "Found " << count << " textures for type: " << typeInt << std::endl;

            for (unsigned int i = 0; i < count; i++)
            {
                aiString str;
                mat->GetTexture(type, i, &str);
                std::string texPath = str.C_Str();

                // Make embedded texture keys unique per model file
                if (!texPath.empty() && texPath[0] == '*')
                    texPath = modelPath + texPath;

                std::string typeName = aiTextureTypeToString(type);
                unsigned int texID = 0;

                // --- DE-DUPLICATION (per model only) ---
                bool alreadyLoaded = false;
                for (auto &tex : local_textures_loaded)
                {
                    if (tex.path == texPath)
                    {
                        texID = tex.id;
                        alreadyLoaded = true;
                        textures.push_back({texID, typeName, texPath});
                        //std::cout << "Reusing existing texture within model: " << texPath << std::endl;
                        break;
                    }
                }
                if (alreadyLoaded)
                    continue;

                // --- Embedded texture ---
                if (!texPath.empty() && texPath.find(modelPath) != std::string::npos && texPath.find('*') != std::string::npos)
                {
                    int texIndex = std::stoi(texPath.substr(texPath.find('*') + 1));
                    if (texIndex >= 0 && texIndex < (int)scene->mNumTextures)
                    {
                        const aiTexture *aTex = scene->mTextures[texIndex];
                        if (aTex)
                        {
                            unsigned char *data = nullptr;
                            int width = 0, height = 0, nrComponents = 0;
                            bool embedded_compressed = (aTex->mHeight == 0);

                            if (embedded_compressed)
                            {
                                stbi_set_flip_vertically_on_load(true);
                                data = stbi_load_from_memory(
                                    reinterpret_cast<unsigned char *>(aTex->pcData),
                                    aTex->mWidth, &width, &height, &nrComponents, 0);
                            }
                            else
                            {
                                width = aTex->mWidth;
                                height = aTex->mHeight;
                                nrComponents = 4;
                                data = (unsigned char *)aTex->pcData;
                            }

                            if (data)
                            {   
                                glGenTextures(1, &texID);
                                GLenum format = (nrComponents == 3 ? GL_RGB : GL_RGBA);
                                glBindTexture(GL_TEXTURE_2D, texID);
                                glTexImage2D(GL_TEXTURE_2D, 0, format, width, height, 0, format, GL_UNSIGNED_BYTE, data);
                                glGenerateMipmap(GL_TEXTURE_2D);

                                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
                                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
                                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
                                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

                                if (embedded_compressed)
                                    stbi_image_free(data);

                                Texture texture = {texID, typeName, texPath};
                                textures.push_back(texture);
                                local_textures_loaded.push_back(texture);
                                //std::cout << "Uploaded embedded texture: " << texPath << std::endl;
                            }
                        }
                    }
                }
                // --- External texture ---
                else if (!texPath.empty())
                {
                    std::string fullpath = (texPath.find(":") == std::string::npos && !directory.empty())
                                            ? directory + "/" + texPath
                                            : texPath;
                    texID = loadTexture(fullpath.c_str());
                    if (texID)
                    {
                        Texture texture = {texID, typeName, texPath};
                        textures.push_back(texture);
                        local_textures_loaded.push_back(texture);
                    }
                }
            }
        }

        return textures;
    }

    Mesh processMesh(aiMesh* mesh, const aiScene* scene, const std::string& directory, const std::string& path) {
        std::vector<Vertex> vertices;
        std::vector<unsigned int> indices;
        std::vector<Texture> textures;

        // --- vertices ---
        for (unsigned int i = 0; i < mesh->mNumVertices; i++) {
            Vertex vertex;

            // Position
            vertex.Position = {
                mesh->mVertices[i].x,
                mesh->mVertices[i].y,
                mesh->mVertices[i].z
            };

            // Normal
            if (mesh->HasNormals()) {
                vertex.Normal = {
                    mesh->mNormals[i].x,
                    mesh->mNormals[i].y,
                    mesh->mNormals[i].z
                };
            } else {
                vertex.Normal = {0.0f, 0.0f, 0.0f};
            }

            // Texture coords
            if (mesh->mTextureCoords[0]) {
                vertex.TexCoords = {
                    mesh->mTextureCoords[0][i].x,
                    mesh->mTextureCoords[0][i].y
                };
            } else {
                vertex.TexCoords = {0.0f, 0.0f};
            }

            vertices.push_back(vertex);
        }

        // --- indices ---
        for (unsigned int i = 0; i < mesh->mNumFaces; i++) {
            aiFace face = mesh->mFaces[i];
            for (unsigned int j = 0; j < face.mNumIndices; j++)
                indices.push_back(face.mIndices[j]);
        }

        // --- textures ---
        if (mesh->mMaterialIndex >= 0) {
            aiMaterial* material = scene->mMaterials[mesh->mMaterialIndex];
            std::vector<Texture> loadedTextures =
                loadMaterialTextures(scene, material, directory, textures, path);
            textures.insert(textures.end(), loadedTextures.begin(), loadedTextures.end());
        }

        // --- bone ---
        if (mesh->mNumBones > 0)
        {
            for (unsigned int i = 0; i < mesh->mNumBones; ++i)
            {
                std::string boneName = mesh->mBones[i]->mName.data;
                int boneIndex = 0;
                if (boneMapping.find(boneName) == boneMapping.end())
                {
                    // new bone
                    boneIndex = numBones;
                    numBones++;
                    BoneInfo bi;
                    bi.offsetMatrix = AiToGlm(mesh->mBones[i]->mOffsetMatrix);
                    boneInfo.push_back(bi);
                    boneMapping[boneName] = boneIndex;
                }
                else
                {
                    boneIndex = boneMapping[boneName];
                }

                // load weights to vertices
                for (unsigned int w = 0; w < mesh->mBones[i]->mNumWeights; ++w)
                {
                    unsigned int vertexId = mesh->mBones[i]->mWeights[w].mVertexId;
                    float weight = mesh->mBones[i]->mWeights[w].mWeight;
                    if (vertexId < vertices.size())
                    {
                        SetVertexBoneData(vertices[vertexId], boneIndex, weight);
                    }
                }
            }
        }

        return Mesh(vertices, indices, textures, true);
    }

    void SetVertexBoneData(Vertex &vertex, int boneID, float weight)
    {
        for (int i = 0; i < MAX_BONES_PER_VERTEX; ++i)
        {
            if (vertex.m_Weights[i] == 0.0f)
            {
                vertex.m_BoneIDs[i] = boneID;
                vertex.m_Weights[i] = weight;
                return;
            }
        }
        // if we reach here, no empty slot. Replace smallest weight if new weight larger
        int minIndex = 0;
        float minWeight = vertex.m_Weights[0];
        for (int i = 1; i < MAX_BONES_PER_VERTEX; ++i)
        {
            if (vertex.m_Weights[i] < minWeight)
            {
                minWeight = vertex.m_Weights[i];
                minIndex = i;
            }
        }
        if (weight > vertex.m_Weights[minIndex])
        {
            vertex.m_Weights[minIndex] = boneID;
            vertex.m_Weights[minIndex] = weight;
        }
    }

    void ReadNodeHeirarchy(double animationTime, const aiNode *node, const glm::mat4 &parentTransform)
    {
        std::string nodeName(node->mName.data);
        glm::mat4 nodeTransform = AiToGlm(node->mTransformation);

        const aiNodeAnim *nodeAnim = nullptr;
        if (animation)
            nodeAnim = FindNodeAnim(animation, nodeName);

        if (nodeAnim)
        {
            // interpolate scaling, rotation, position
            glm::vec3 scaling;
            InterpolateScaling(scaling, nodeAnim, animationTime);
            glm::quat rotation;
            InterpolateRotation(rotation, nodeAnim, animationTime);
            glm::vec3 translation;
            InterpolatePosition(translation, nodeAnim, animationTime);
            nodeTransform = ComposeTransform(translation, rotation, scaling);

            // std::cout << "Node " << nodeName
            //   << " translation: " << translation.x << "," << translation.y << "," << translation.z
            //   << " rotation: " << rotation.x << "," << rotation.y << "," << rotation.z << "," << rotation.w
            //   << " scaling: " << scaling.x << "," << scaling.y << "," << scaling.z
            //   << std::endl;
        }

        glm::mat4 globalTransform = parentTransform * nodeTransform;

        if (boneMapping.find(nodeName) != boneMapping.end())
        {
            unsigned int boneIndex = boneMapping[nodeName];
            glm::mat4 offset = boneInfo[boneIndex].offsetMatrix;
            boneInfo[boneIndex].finalTransform = globalInverseTransform * globalTransform * offset;

            if (boneIndex < 5)
            {
                // std::cout << "Bone " << nodeName << " finalTransform[3]: "
                //               << boneInfo[boneIndex].finalTransform[3][0] << ", "
                //               << boneInfo[boneIndex].finalTransform[3][1] << ", "
                //               << boneInfo[boneIndex].finalTransform[3][2] << std::endl;
            }
        }

        for (unsigned int i = 0; i < node->mNumChildren; ++i)
        {
            ReadNodeHeirarchy(animationTime, node->mChildren[i], globalTransform);
        }
    }

    // Helper functions converting between ai and glm
    static glm::mat4 AiToGlm(const aiMatrix4x4 &m)
    {
        glm::mat4 out;
        out[0][0] = (float)m.a1;
        out[1][0] = (float)m.a2;
        out[2][0] = (float)m.a3;
        out[3][0] = (float)m.a4;
        out[0][1] = (float)m.b1;
        out[1][1] = (float)m.b2;
        out[2][1] = (float)m.b3;
        out[3][1] = (float)m.b4;
        out[0][2] = (float)m.c1;
        out[1][2] = (float)m.c2;
        out[2][2] = (float)m.c3;
        out[3][2] = (float)m.c4;
        out[0][3] = (float)m.d1;
        out[1][3] = (float)m.d2;
        out[2][3] = (float)m.d3;
        out[3][3] = (float)m.d4;
        return out;
    }

    static glm::vec3 AiToGlm(const aiVector3D &v)
    {
        return glm::vec3(v.x, v.y, v.z);
    }
    static glm::quat AiToGlm(const aiQuaternion &q)
    {
        return glm::quat(q.w, q.x, q.y, q.z);
    }
    static glm::mat4 ComposeTransform(const glm::vec3 &T, const glm::quat &R, const glm::vec3 &S)
    {
        glm::mat4 m = glm::translate(glm::mat4(1.0f), T) * glm::mat4_cast(R) * glm::scale(glm::mat4(1.0f), S);
        return m;
    }

    // Find node animation channel by name
    const aiNodeAnim *FindNodeAnim(const aiAnimation *anim, const std::string &nodeName)
    {
        for (unsigned int i = 0; i < anim->mNumChannels; ++i)
        {
            const aiNodeAnim *ch = anim->mChannels[i];
            if (std::string(ch->mNodeName.data) == nodeName)
                return ch;
        }
        return nullptr;
    }

    // Interpolation helpers:
    unsigned int FindPositionIndex(const aiNodeAnim *nodeAnim, double animationTime)
    {
        for (unsigned int i = 0; i + 1 < nodeAnim->mNumPositionKeys; ++i)
        {
            if (animationTime < nodeAnim->mPositionKeys[i + 1].mTime)
                return i;
        }
        return 0;
    }
    unsigned int FindRotationIndex(const aiNodeAnim *nodeAnim, double animationTime)
    {
        for (unsigned int i = 0; i + 1 < nodeAnim->mNumRotationKeys; ++i)
        {
            if (animationTime < nodeAnim->mRotationKeys[i + 1].mTime)
                return i;
        }
        return 0;
    }
    unsigned int FindScalingIndex(const aiNodeAnim *nodeAnim, double animationTime)
    {
        for (unsigned int i = 0; i + 1 < nodeAnim->mNumScalingKeys; ++i)
        {
            if (animationTime < nodeAnim->mScalingKeys[i + 1].mTime)
                return i;
        }
        return 0;
    }

    void InterpolatePosition(glm::vec3 &out, const aiNodeAnim *nodeAnim, double animationTime)
    {
        if (nodeAnim->mNumPositionKeys == 1)
        {
            out = AiToGlm(nodeAnim->mPositionKeys[0].mValue);
            return;
        }
        unsigned int idx = FindPositionIndex(nodeAnim, animationTime);
        unsigned int nextIdx = idx + 1;
        double t1 = nodeAnim->mPositionKeys[idx].mTime;
        double t2 = nodeAnim->mPositionKeys[nextIdx].mTime;
        double factor = (animationTime - t1) / (t2 - t1);
        const aiVector3D &start = nodeAnim->mPositionKeys[idx].mValue;
        const aiVector3D &end = nodeAnim->mPositionKeys[nextIdx].mValue;
        glm::vec3 s = AiToGlm(start);
        glm::vec3 e = AiToGlm(end);
        out = glm::mix(s, e, (float)factor);
    }

    void InterpolateScaling(glm::vec3 &out, const aiNodeAnim *nodeAnim, double animationTime)
    {
        if (nodeAnim->mNumScalingKeys == 1)
        {
            out = AiToGlm(nodeAnim->mScalingKeys[0].mValue);
            return;
        }
        unsigned int idx = FindScalingIndex(nodeAnim, animationTime);
        unsigned int nextIdx = idx + 1;
        double t1 = nodeAnim->mScalingKeys[idx].mTime;
        double t2 = nodeAnim->mScalingKeys[nextIdx].mTime;
        double factor = (animationTime - t1) / (t2 - t1);
        glm::vec3 s = AiToGlm(nodeAnim->mScalingKeys[idx].mValue);
        glm::vec3 e = AiToGlm(nodeAnim->mScalingKeys[nextIdx].mValue);
        out = glm::mix(s, e, (float)factor);
    }

    void InterpolateRotation(glm::quat &out, const aiNodeAnim *nodeAnim, double animationTime)
    {
        if (nodeAnim->mNumRotationKeys == 1)
        {
            out = AiToGlm(nodeAnim->mRotationKeys[0].mValue);
            return;
        }
        unsigned int idx = FindRotationIndex(nodeAnim, animationTime);
        unsigned int nextIdx = idx + 1;
        double t1 = nodeAnim->mRotationKeys[idx].mTime;
        double t2 = nodeAnim->mRotationKeys[nextIdx].mTime;
        double factor = (animationTime - t1) / (t2 - t1);
        glm::quat q1 = AiToGlm(nodeAnim->mRotationKeys[idx].mValue);
        glm::quat q2 = AiToGlm(nodeAnim->mRotationKeys[nextIdx].mValue);
        out = glm::slerp(q1, q2, (float)factor);
    }

};

// ==============================================
// Skybox (Cubemap)
// ==============================================
class Skybox {
public:
    unsigned int VAO, VBO, textureID;

    bool init(const std::vector<std::string>& faces) {
        float skyboxVertices[] = {
            -1.0f,  1.0f, -1.0f,
            -1.0f, -1.0f, -1.0f,
             1.0f, -1.0f, -1.0f,
             1.0f, -1.0f, -1.0f,
             1.0f,  1.0f, -1.0f,
            -1.0f,  1.0f, -1.0f,

            -1.0f, -1.0f,  1.0f,
            -1.0f, -1.0f, -1.0f,
            -1.0f,  1.0f, -1.0f,
            -1.0f,  1.0f, -1.0f,
            -1.0f,  1.0f,  1.0f,
            -1.0f, -1.0f,  1.0f,

             1.0f, -1.0f, -1.0f,
             1.0f, -1.0f,  1.0f,
             1.0f,  1.0f,  1.0f,
             1.0f,  1.0f,  1.0f,
             1.0f,  1.0f, -1.0f,
             1.0f, -1.0f, -1.0f,

            -1.0f, -1.0f,  1.0f,
            -1.0f,  1.0f,  1.0f,
             1.0f,  1.0f,  1.0f,
             1.0f,  1.0f,  1.0f,
             1.0f, -1.0f,  1.0f,
            -1.0f, -1.0f,  1.0f,

            -1.0f,  1.0f, -1.0f,
             1.0f,  1.0f, -1.0f,
             1.0f,  1.0f,  1.0f,
             1.0f,  1.0f,  1.0f,
            -1.0f,  1.0f,  1.0f,
            -1.0f,  1.0f, -1.0f,

            -1.0f, -1.0f, -1.0f,
            -1.0f, -1.0f,  1.0f,
             1.0f, -1.0f, -1.0f,
             1.0f, -1.0f, -1.0f,
            -1.0f, -1.0f,  1.0f,
             1.0f, -1.0f,  1.0f
        };

        glGenVertexArrays(1, &VAO);
        glGenBuffers(1, &VBO);
        glBindVertexArray(VAO);
        glBindBuffer(GL_ARRAY_BUFFER, VBO);
        glBufferData(GL_ARRAY_BUFFER, sizeof(skyboxVertices), skyboxVertices, GL_STATIC_DRAW);

        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), (void*)0);

        textureID = loadCubemap(faces);
        return textureID != 0;
    }

    void draw(const Shader& shader, Camera& camera, const glm::mat4& projection) const {
        glDepthFunc(GL_LEQUAL);
        shader.use();
        glm::mat4 view = glm::mat4(glm::mat3(camera.GetViewMatrix()));
        shader.setMat4("view", view);
        shader.setMat4("projection", projection);

        glBindVertexArray(VAO);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_CUBE_MAP, textureID);
        glDrawArrays(GL_TRIANGLES, 0, 36);
        glBindVertexArray(0);
        glDepthFunc(GL_LESS);
    }
};

// ==============================================
// Application
// ==============================================
class Application {
public:
    GLFWwindow* window = nullptr;
    Camera camera{ glm::vec3(0.0f, 0.0f, 0.0f) };
    float deltaTime = 0.0f;
    float lastFrame = 0.0f;
    bool firstMouse = true;
    float lastX = SCR_WIDTH / 2.0f;
    float lastY = SCR_HEIGHT / 2.0f;
    bool gameOver = false;

    std::vector<Fish> fishes;
    int fishCount = 0;

    Skybox skybox;
    Model fishModel;
    Shader* skyboxShader = nullptr;
    Shader* fishShader = nullptr;

    bool init() {
        // Init GLFW
        glfwInit();
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

#ifdef __APPLE__
        glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
#endif
        // Window
        window = glfwCreateWindow(SCR_WIDTH, SCR_HEIGHT, "OOP OpenGL", nullptr, nullptr);
        if (!window) {
            std::cout << "Failed to create GLFW window\n";
            glfwTerminate();
            return false;
        }
        glfwMakeContextCurrent(window);
        glfwSetWindowUserPointer(window, this);
        glfwSetFramebufferSizeCallback(window, framebufferCallback);
        glfwSetCursorPosCallback(window, mouseCallback);
        glfwSetScrollCallback(window, scrollCallback);
        glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);

        if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
            std::cout << "Failed to initialize GLAD\n";
            return false;
        }

        glEnable(GL_DEPTH_TEST);

        skyboxShader = new Shader("skybox.vs", "skybox.fs");
        fishShader = new Shader("animation.vs", "animation.fs");

        std::vector<std::string> faces = {
            FileSystem::getPath("resources/textures/skybox/right.jpg"),
            FileSystem::getPath("resources/textures/skybox/left.jpg"),
            FileSystem::getPath("resources/textures/skybox/top.jpg"),
            FileSystem::getPath("resources/textures/skybox/bottom.jpg"),
            FileSystem::getPath("resources/textures/skybox/front.jpg"),
            FileSystem::getPath("resources/textures/skybox/back.jpg")
        };
        skybox.init(faces);
        fishModel.init(MODEL_FISH_PATH);

        initFishes();

        camera.MovementSpeed = 5.0f;

        return true;
    }

    void initFishes() {
        srand(static_cast<unsigned int>(time(0)));
        for (int i = 0; i < GENERATE_FISH; ++i) {
            glm::vec3 spawn(
                ((rand() % 10000) / 10000.0f - 0.5f) * 15.0f,
                ((rand() % 10000) / 10000.0f - 0.5f) * 10.0f,
                ((rand() % 10000) / 10000.0f - 0.5f) * 15.0f
            );
            Fish f;
            f.spawnCenter = spawn;
            f.position = spawn;
            f.target = spawn + glm::vec3(
                ((rand() % 10000) / 10000.0f - 0.5f) * 4.0f,
                ((rand() % 10000) / 10000.0f - 0.5f) * 4.0f,
                ((rand() % 10000) / 10000.0f - 0.5f) * 4.0f
            );
            f.speed = 0.5f + ((rand() % 10000) / 10000.0f) * 1.5f;
            fishes.push_back(f);
        }
        fishCount = GENERATE_FISH;
        renderHUD();
    }

    void updateFishes(float deltaTime) {
        for (size_t i = 0; i < fishes.size();) {
            Fish& f = fishes[i];

            glm::vec3 direction = glm::normalize(f.target - f.position);
            f.position += direction * f.speed * deltaTime;

            if (glm::length(f.target - f.position) < 0.1f) {
                f.target = f.spawnCenter + glm::vec3(
                    ((rand() % 10000) / 10000.0f - 0.5f) * 4.0f,
                    ((rand() % 10000) / 10000.0f - 0.5f) * 4.0f,
                    ((rand() % 10000) / 10000.0f - 0.5f) * 4.0f
                );
            }

            float distance = glm::length(camera.Position - f.position);
            if (distance < CATCH_RADIUS) {
                fishes.erase(fishes.begin() + i);
                fishCount--;

                renderHUD();
                continue;
            }
            ++i;
        }
    }

    void renderHUD() {
        std::cout << "\rFish left: " << fishCount << " " << std::flush;
        std::stringstream ss;
        ss << "Hungry_Fish_3D - Fish left: " << fishCount;
        glfwSetWindowTitle(window, ss.str().c_str());

        if (fishCount == 0) {
            glfwSetWindowTitle(window, "Hungry_Fish_3D - You're full. Press Esc to exit.");
            std::cout << "\nYou're full. Press Esc to exit." << std::endl;
            gameOver = true;
        }
    }

    void renderFishes(const glm::mat4& view, const glm::mat4& projection, float deltaTime) {
        fishShader->use();

        fishModel.UpdateAnimation(deltaTime);

        std::vector<glm::mat4> boneMatrices;
        fishModel.GetBoneMatrices(boneMatrices);

        if (boneMatrices.size() < MAX_BONES)
            boneMatrices.resize(MAX_BONES, glm::mat4(1.0f));

        for (const auto& f : fishes) {
            glm::mat4 model = glm::mat4(1.0f);
            model = glm::translate(model, f.position);

            // Compute direction and yaw (rotation around Y-axis)
            // glm::vec3 dir = glm::normalize(f.target - f.position);
            // float yaw = atan2(dir.x, dir.z);

            // Compute pitch (tilt up/down based on direction.y)
            //float pitch = asin(glm::clamp(dir.y, -1.0f, 1.0f));

            // Apply rotations: yaw (Y-axis) then pitch (X-axis)
            // model = glm::rotate(model, yaw, glm::vec3(0.0f, 1.0f, 0.0f));
            // model = glm::rotate(model, -pitch, glm::vec3(0.5f, 0.0f, 0.0f));

            //  Add a body sway (left-right oscillation)
            // float sway = sin(glfwGetTime() * 6.0f + f.position.x * 0.5f) * glm::radians(10.0f);
            // model = glm::rotate(model, sway, glm::vec3(0.0f, 1.0f, 0.0f));

            //  Slight roll for more natural swimming (Z-axis wobble)
            // float roll = sin(glfwGetTime() * 3.0f + f.position.z) * glm::radians(3.0f);
            // model = glm::rotate(model, roll, glm::vec3(0.0f, 0.0f, 1.0f));

            // Scale the fish model
            model = glm::scale(model, glm::vec3(0.7f));

            // Set shader uniforms and draw
            fishShader->setMat4("model", model);
            fishShader->setMat4("view", view);
            fishShader->setMat4("projection", projection);
            // Upload bone matrices individually to shader as bones[0], bones[1], ...
            for (size_t bi = 0; bi < boneMatrices.size(); ++bi)
            {
                std::string name = "bones[" + std::to_string(bi) + "]";
                GLint loc = glGetUniformLocation(fishShader->ID, name.c_str());
                if (loc != -1)
                {
                    glUniformMatrix4fv(loc, 1, GL_FALSE, glm::value_ptr(boneMatrices[bi]));
                }
            }

            fishModel.draw(*fishShader);
        }
    }

    void run() {
        while (!glfwWindowShouldClose(window)) {
            float currentFrame = static_cast<float>(glfwGetTime());
            deltaTime = currentFrame - lastFrame;
            lastFrame = currentFrame;

            processInput();
            updateFishes(deltaTime);
            render(deltaTime);
            glfwSwapBuffers(window);
            glfwPollEvents();
        }
        glfwTerminate();
    }

private:
    void render(float deltaTime) {
        glClearColor(0.1f, 0.1f, 0.1f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        glm::mat4 projection = glm::perspective(glm::radians(camera.Zoom),
            (float)SCR_WIDTH / (float)SCR_HEIGHT, 0.1f, 100.0f);

        glm::mat4 view = camera.GetViewMatrix();

        skyboxShader->use();
        skybox.draw(*skyboxShader, camera, projection);

        renderFishes(view,projection,deltaTime);
    }

    void processInput() {
        if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS)
            glfwSetWindowShouldClose(window, true);

        if (gameOver) return;

        if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
            camera.ProcessKeyboard(FORWARD, deltaTime);
        if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)
            camera.ProcessKeyboard(BACKWARD, deltaTime);
        if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)
            camera.ProcessKeyboard(LEFT, deltaTime);
        if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)
            camera.ProcessKeyboard(RIGHT, deltaTime);
    }

    // Static Callbacks to redirect to instance methods
    static void framebufferCallback(GLFWwindow* w, int width, int height) {
        glViewport(0, 0, width, height);
    }

    static void mouseCallback(GLFWwindow* w, double xpos, double ypos) {
        auto* app = static_cast<Application*>(glfwGetWindowUserPointer(w));
        if (!app) return;

        float x = static_cast<float>(xpos);
        float y = static_cast<float>(ypos);

        if (app->firstMouse) {
            app->lastX = x;
            app->lastY = y;
            app->firstMouse = false;
        }

        float xoffset = x - app->lastX;
        float yoffset = app->lastY - y;
        app->lastX = x;
        app->lastY = y;

        app->camera.ProcessMouseMovement(xoffset, yoffset);
    }

    static void scrollCallback(GLFWwindow* w, double xoffset, double yoffset) {
        auto* app = static_cast<Application*>(glfwGetWindowUserPointer(w));
        if (app)
            app->camera.ProcessMouseScroll(static_cast<float>(yoffset));
    }
};

// ==============================================
// Main Entry
// ==============================================
int main() {
    Application app;
    if (!app.init()) return -1;
    app.run();
    return 0;
}


// ==============================================
// utility function for loading a 2D texture from file
// ==============================================

unsigned int loadTexture(char const * path)
{
    unsigned int textureID;
    glGenTextures(1, &textureID);

    int width, height, nrComponents;
    unsigned char *data = stbi_load(path, &width, &height, &nrComponents, 0);
    if (data)
    {
        GLenum format;
        if (nrComponents == 1)
            format = GL_RED;
        else if (nrComponents == 3)
            format = GL_RGB;
        else if (nrComponents == 4)
            format = GL_RGBA;

        glBindTexture(GL_TEXTURE_2D, textureID);
        glTexImage2D(GL_TEXTURE_2D, 0, format, width, height, 0, format, GL_UNSIGNED_BYTE, data);
        glGenerateMipmap(GL_TEXTURE_2D);

        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

        stbi_image_free(data);
    }
    else
    {
        std::cout << "Texture failed to load at path: " << path << std::endl;
        stbi_image_free(data);
    }

    return textureID;
}

unsigned int loadCubemap(vector<std::string> faces)
{
    unsigned int textureID;
    glGenTextures(1, &textureID);
    glBindTexture(GL_TEXTURE_CUBE_MAP, textureID);

    int width, height, nrChannels;
    for (unsigned int i = 0; i < faces.size(); i++)
    {
        unsigned char *data = stbi_load(faces[i].c_str(), &width, &height, &nrChannels, 0);
        if (data)
        {
            glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + i, 0, GL_RGB, width, height, 0, GL_RGB, GL_UNSIGNED_BYTE, data);
            stbi_image_free(data);
        }
        else
        {
            std::cout << "Cubemap texture failed to load at path: " << faces[i] << std::endl;
            stbi_image_free(data);
        }
    }
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);

    return textureID;
}

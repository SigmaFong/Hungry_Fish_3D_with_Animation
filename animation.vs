#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aTex;
layout(location = 2) in ivec4 aBoneIDs;
layout(location = 3) in vec4 aWeights;

uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;
uniform mat4 bones[100]; // MAX_BONES

out vec2 TexCoord;

void main()
{
    mat4 skinMat = mat4(0.0);
    // Skinning: combine bone transforms weighted
    skinMat += bones[aBoneIDs.x] * aWeights.x;
    skinMat += bones[aBoneIDs.y] * aWeights.y;
    skinMat += bones[aBoneIDs.z] * aWeights.z;
    skinMat += bones[aBoneIDs.w] * aWeights.w;

    vec4 localPos = skinMat * vec4(aPos, 1.0);
    gl_Position = projection * view * model * localPos;
    TexCoord = aTex;
}
#version 330 core
out vec4 FragColor;
in vec2 TexCoord;

uniform sampler2D material_diffuse;

void main()
{
    vec4 col = texture(material_diffuse, TexCoord);
    FragColor = col;
}
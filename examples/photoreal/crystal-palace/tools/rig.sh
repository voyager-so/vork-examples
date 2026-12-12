set -eu
mkdir -p generated/meshes
gcc -O1 -Iassets tools/extract.c assets/ufbx.c -lm -o generated/extract
for file in assets/*.fbx;do
 generated/extract "$file" > "generated/meshes/$(basename "$file" .fbx).mesh"
done

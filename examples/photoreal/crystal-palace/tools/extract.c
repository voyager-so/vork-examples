#include "ufbx.h"
#include <stdio.h>
int main(int argc,char**argv){
 ufbx_load_opts o={0};
 o.target_axes=ufbx_axes_right_handed_y_up;o.target_unit_meters=1;
 ufbx_scene*s=ufbx_load_file(argv[1],&o,NULL);
 if(!s)return 1;
 for(size_t j=0;j<s->meshes.count;j++){
  ufbx_mesh*m=s->meshes.data[j];
  ufbx_node*n=m->instances.data[0];
  if(!m->skin_deformers.count)continue;
  ufbx_skin_deformer*d=m->skin_deformers.data[0];
  printf("mesh %s\n",n->name.data);
  for(int i=0;i<m->materials.count;i++)printf("mat %d %s\n",i,m->materials.data[i]->name.data);
  for(int i=0;i<d->clusters.count;i++){
   ufbx_skin_cluster*c=d->clusters.data[i];ufbx_vec3 p=c->bone_node->node_to_world.cols[3];
   printf("bone %d %g %g %g %s\n",i,p.x,p.y,p.z,c->bone_node->name.data);
  }
  for(int i=0;i<m->faces.count;i++){
   uint32_t idx[1024];
   int count=ufbx_triangulate_face(idx,1024,m,m->faces.data[i]);
   for(int l=0;l<3*count;l++){
    unsigned k=idx[l];
    ufbx_vec3 p=ufbx_transform_position(&n->geometry_to_world,ufbx_get_vertex_vec3(&m->vertex_position,k));
    ufbx_vec3 norm=ufbx_transform_direction(&n->geometry_to_world,ufbx_get_vertex_vec3(&m->vertex_normal,k));
    ufbx_vec2 uv=ufbx_get_vertex_vec2(&m->vertex_uv,k);
    printf("%u %g %g %g %g %g %g %g %g",m->face_material.count?m->face_material.data[i]:0,p.x,p.y,p.z,norm.x,norm.y,norm.z,uv.x,1-uv.y);
    ufbx_skin_vertex v=d->vertices.data[m->vertex_indices.data[k]];
    for(int b=0;b<4;b++){
     if(b<v.num_weights){ufbx_skin_weight w=d->weights.data[v.weight_begin+b];printf(" %d %g",w.cluster_index,w.weight);}
     else printf(" 0 0");
    }
    puts("");
   }
  }
 }
}

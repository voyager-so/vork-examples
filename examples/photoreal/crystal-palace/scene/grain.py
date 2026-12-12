from pathlib import Path
import numpy as np
from PIL import Image

src = Path("assets")


def make(p, M):
    images = {}

    rng=np.random.default_rng(897)
    def apply(k, asset, crop, side):
        tint = np.array(M[k]["inputs"]["base_color"]) ** 0.4545
        for channel in ["Diffuse", "Rough"]:
            a = Image.open(src / (asset + channel + ".jpg")).convert("L")
            if crop:
                a = a.crop(crop).transpose(Image.Transpose.ROTATE_90)
            a = a.resize(side)
            name = k + channel
            v = np.array(a, float)
            if crop:
                # Scuffed grain, dark water at the ends, fine wear at foot height.
                rows,cols=np.indices(v.shape)
                edge=np.minimum(rows,v.shape[0]-1-rows)
                end=np.exp(-edge/rng.uniform(10,85))
                noise=np.asarray(Image.fromarray(rng.normal(size=(73,7)).astype("float32")).resize(side))
                v*=np.clip(1+.093*noise-.25*end,.46,1.32)
                if k.startswith("wet") and channel=="Rough":
                    v*=np.clip(.32+.32*noise,.07,.96)
            if channel == "Diffuse":
                v = v / max(1, v.mean())
                if crop:
                    v = 0.29 + 0.71 * v
                    v[:, [0, -1]] *= 0.38
                v = np.clip(v[:, :, None] * tint * 255, 0, 255)
                key = "base_color"
            else:
                key = "specular_roughness"
                v = np.clip(v * 0.68 + 38, 55, 225)
            Image.fromarray(v.astype("uint8")).save(p / (name + ".jpg"), quality=94)
            images[name] = dict(file=name + ".jpg")
            if channel == "Rough":
                images[name]["color_space"] = "Non-Color"
            M[k]["inputs"][key] = dict(image=name)

    for i in range(33):
        y = 13+(i*283)%1925
        k='oak'+str(i) if i<27 else 'wet'+str(i-27)
        shade=rng.uniform(.62,1.12) if i<27 else rng.uniform(.31,.56)
        M[k]=dict(inputs=dict(base_color=[.295*shade,.172*shade,.091*shade]))
        apply(
            k,
            ["weathered_brown_planks", "wood_floor_deck"][i % 2],
            (0, y, 2048, y + 93),
            (96, 2048),
        )
    apply("stone", "grey_plaster", None, (1024, 1024))
    apply("iron", "green_metal_rust", None, (512, 512))
    apply("bluepaint", "green_metal_rust", None, (768,768))
    apply("putty", "grey_plaster", None, (512,512))
    # Soot accumulates against the putty and washes down in fine rain streaks.
    y,x=np.mgrid[0:512,0:128]
    for i in range(8):
        def patch(w,h):
            a=rng.normal(0,1,(h,w)).astype("float32")
            return np.asarray(Image.fromarray(a).resize((128,512)))
        grit=np.exp(-np.minimum(x,127-x)/3.8)+np.exp(-np.minimum(y,511-y)/18.)
        wash=np.clip(.27+.11*patch(79,3)+.17*patch(6,8)+.38*grit+.055*patch(128,512),0,1.23)
        key='wash'+str(i)
        v=np.clip(255*(.019+i*.0045+(.05+.023*i)*wash),1,250)
        Image.fromarray(v.astype('uint8')).save(p/(key+'.png'))
        images[key]=dict(file=key+'.png',color_space='Non-Color')
        M['pane'+str(i)]['inputs']['specular_roughness']=dict(image=key)
    return images

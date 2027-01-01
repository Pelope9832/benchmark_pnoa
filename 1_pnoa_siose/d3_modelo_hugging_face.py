if False: #Descargar
    raise Exception("""Se descarga desde powershell en el ordenador del ITM y luego se sube 
    (esta opcion aparece en hugging face en descargar)""")
    #Esto es debido a que la máquina virtual no tiene conexion a hugging face --> no se probo usando el RemotePort
    
elif True: #Inferecnia
    from pathlib import Path
    
    import numpy as np
    import torch
    from PIL import Image
    
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
    
    MODEL_PATH = "/home/master/Entornos/8_fine_tunning_doctorado/segformer-b2-finetuned-with-LoveDA"    
    IMAGE_PATH = "/home/master/Entornos/8_fine_tunning_doctorado/dataset_multi_gsd/1_maranosa/2020_gsd0.5/images/1_maranosa_2020_gsd0.5_441493_4456595.jpg"
    IMAGE_PATH = "ejemplo1.jpg"

    image = Image.open(IMAGE_PATH).convert("RGB")

    processor = SegformerImageProcessor.from_pretrained(MODEL_PATH)    
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL_PATH)       
    
    inputs = processor(images=image, return_tensors="pt") # Preprocesado   
    with torch.no_grad(): outputs = model(**inputs) # Inferencia    
    
    upsampled_logits = torch.nn.functional.interpolate( # Reescalar al tamaño original
        outputs.logits, #logits:  [batch, num_classes, H/4, W/4]
        size=image.size[::-1], # (alto, ancho)
        mode="bilinear",
        align_corners=False,
    )
    
    # Clase ganadora en cada píxel    
    pred_seg = upsampled_logits.argmax(dim=1)[0]    
    mask = pred_seg.cpu().numpy().astype(np.uint8)    
    #print("Clases encontradas:", np.unique(mask))
    
    Image.fromarray(mask).save("mascara_clases.png") # máscara cruda: (la clase 1 recibe un 1)
    

    #print(model.config.id2label): {0: 'Ignore', 1: 'Background', 2: 'Building', 3: 'Road', 4: 'Water', 5: 'Barren', 6: 'Forest', 7: 'Agricultural'}
    palette = np.array([
        [0, 0, 0], # 0 Ignore -> negro
        [255, 255, 255], # 1 Background -> blanco
        [220, 20, 60], # 2 Building -> rojo oscuro
        [128, 128, 128], # 3 Road -> gris
        [30, 144, 255], # 4 Water -> azul
        [210, 180, 140], # 5 Barren -> marrón claro
        [34, 139, 34], # 6 Forest -> verde bosque
        [255, 215, 0], # 7 Agricultural -> amarillo
    ], dtype=np.uint8)
    
    rgb_mask = palette[mask]
    Image.fromarray(rgb_mask).save("mascara_color.png") # máscara con colores 

    overlay = Image.blend(image, Image.fromarray(rgb_mask), alpha=0.5) #alpha: porcentaje de transparencia
    overlay.save("overlay_50.png")


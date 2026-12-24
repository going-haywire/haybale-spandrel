# Upscaler

## Inlets

- **Model** · `MODEL_REF` — Model to load: a catalog entry or a file
- **Execute** · `EXEC` — Lists the folder's files again
- **Pattern** · `STRING` — File names to match, such as *.png  
    
  Separate patterns with ; as in *.png;*.jpg  
  * any characters,   
  ? one character,   
  [abc] one of a, b or c  
  Upper and lower case match alike;   
  empty matches every file
- **Input Folder** · `FOLDER_PATH` — Folder to list
- **Output Folder** · `FOLDER_PATH` — Folder the file goes in
- **Output Extension** · `STRING` — File extension, png or jpg or tiff

## Outlets

- **Next** · `EXEC` — Runs once the folder exists
- **Image** · `IMAGE` — The processed image
- **Path** · `FILE_PATH` — The composed file path

## Reference

- Ports: `in_slot_0` (`haybale-models:type:MODEL_REF`), `in_execute` (`haywire-core:type:EXEC`), `in_slot_2` (`haywire-core:type:STRING`), `in_slot_1` (`haywire-core:type:FOLDER_PATH`), `in_slot_3` (`haywire-core:type:FOLDER_PATH`), `in_slot_4` (`haywire-core:type:STRING`), `out_next` (`haywire-core:type:EXEC`), `out_out_image` (`haybale-image:type:IMAGE`), `out_path` (`haywire-core:type:FILE_PATH`)

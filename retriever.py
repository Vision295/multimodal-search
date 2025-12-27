### sudo docker start milvus-standalone


from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection

from transformers import CLIPTokenizer, CLIPModel, CLIPProcessor

from PIL import Image
import torch
import numpy as np




class ImageDataBase:

      def __init__(self) -> None:
            # Schema Defintion
            self.col = Collection("Images")
            self.col.load()


class TextDataBase:
     
      def __init__(self) -> None:
            # Schema Definition
            self.col = Collection("Texts")
            self.col.load()


class Retriever:

      def __init__(self, imageDB:ImageDataBase, textDB:TextDataBase, model_name) -> None:
            self.imageDB = imageDB
            self.textDB = textDB
            self.model_name = model_name

            self.searchOutput = None
            self.result:tuple[list[float], list[float]]
            self.embedding:list[list[float]]

            self.processor:CLIPProcessor
            self.model:CLIPModel
            self.tokenizer:CLIPTokenizer

            # Load the CLIP model and processor
            self.model = CLIPModel.from_pretrained(self.model_name)
            self.processor = CLIPProcessor.from_pretrained(self.model_name)

      def loadSearch(self, for_text:bool):
            # Load for search
            if for_text:
                  self.textDB.col.load()
            else:
                  self.imageDB.col.load()

      async def endSearch(self, for_text:bool, inputs):
            # Forward pass through the text encoder
            with torch.no_grad():  # no gradients needed for embeddings
                  if not for_text:
                        emb = self.model.get_text_features(**inputs)
                  else:
                        emb = self.model.get_image_features(**inputs)
                  self.embedding = emb.cpu().numpy().astype("float32").tolist()

            if for_text:
                  col = self.textDB.col
                  field_name = "textVec"
            else :
                  col = self.imageDB.col
                  field_name = "imageVec"

            self.searchOutput = col.search(
                  data=self.embedding, 
                  anns_field=field_name, 
                  param={"search_list": self.textDB.col.num_entities}, 
                  limit=3,
                  output_fields=[]
            )
            col.release()

            if self.searchOutput:
                  self.result = self.searchOutput[0].ids, self.searchOutput[0].distances
                  return self.result
            return None
            

      async def searchForQuery(self, image):
            self.loadSearch(True)

            # Preprocess the image
            inputs = self.processor(images=image, return_tensors="pt")

            # Forward pass through image encoder
            return await self.endSearch(True, inputs)
      
      async def searchForImage(self, text:str):
            self.loadSearch(False)

            # Load the model and tokenizer
            self.tokenizer = CLIPTokenizer.from_pretrained(self.model_name)

            # Tokenize the text
            inputs = self.tokenizer([text], padding=True, return_tensors="pt")


            return await self.endSearch(False, inputs)






async def main():
      connections.connect("default", host="localhost", port="19530")

      textDB = TextDataBase()
      imageDB = ImageDataBase()
      retriever = Retriever(imageDB, textDB, "openai/clip-vit-base-patch32")
      # Search
      text = "A man riding a bicycle on a city street."
      await retriever.searchForImage(text)
      print(retriever.result)

      image_path = "data/query/images/animal.jpg"
      await retriever.searchForQuery(image_path)
      print(retriever.result)

      return 

# Report : 
## Code Base
### __FILE__ : db_manager 
create database, connect to database, clear/remove database
### __FILE__ : retriever 
#### __CLASS__ : `textDataBase and imageDataBase`:
    retrieving from the dataset loaded or created using db_manager
#### __CLASS__ : `retriever (textDB, imageDB)`:	
    - `init()` &rarr; initializes all composent : databse columns and model for retrieving the datas
	- `startSearch()` &rarr; starts the connection
	- `searchForQuery()` &rarr; searches for a query from an image using the model provided in init
	- `searchForImage()` &rarr; searches for an image from a query using the model provided in init
	- `endSearch()` &rarr; perform the actual research on the model and closes the connection
### __FILE__ : app.py 				(file)
- `HTML_PAGE` &rarr; HTML_page : contains two fields, a button and two division blocks to print content
- `index()`	&rarr; field to enter the query ( runs retriever.`searchForImage(content of field)` )
- `upload_image()` &rarr; image field to enter the image ( runs `retriever.searchForQuery(uploaded image)` )


## Conclusion
I can't analyze my results with precision : the number of images to compare with is too high. Furthermore, the model seems very accurate : it retrieves accurate images. The queries are guessable from the image retrieval which is a sign of good performance. The results are very similar for image retrieval from query and text retriever from image.
Through this homework I learnt the basics of quart and understood the usefullness of diskANN through real application.

## AI Usage
I used AI to understand how to use milvus and quart that's it. The prompts I used were like this :
"generate basic milvus text/image retriever" 
"generate basic app.py using python Quart"
"generate basic app.py with a field using python Quart"
"generate a basic app.py with an uploadable image using python Quart"
"generate a basic app.py with some images on a page"
After all this I combined them together and organized the code.

To run the model you have to run the cells in the notebook file run.ipynb. This code loads the two models in the project. It loads the input file eval.csv, runs the model and produces a new file 'outputEval.csv'. The output file has a column 'indices' with the model predicted indices. Then the file calculateAcc.py can be run to see the prediction accuracy. The scoring.py script can be run to evaluate the model using the f1 metric expected in the codabench competition.

To run the models on the outputWOlabels.csv you have to open the run.ipynb file and in the first cell, right after the imports change the line evalFile = True to evalFile = False. Running the notebook produces an output file outputWOlabelsWithPredictions.csv which fills up the outputWOlabels.csv indices column with the models predictions.

The model was made fully in notebooks using google colab, but in case it is needed to run it from the teminal then run.py does the same as run.ipynb.
For the model to run four folders need to be downloaded from a google drive below and put in the project directory. The folder names are the following:
ner_model_ITALIANXXL
ner_model_TURKISH
tokenizer_ITALIANXXL
tokenizer_TURKISH
The link to google drive is the following:
https://drive.google.com/drive/folders/1WtfWSwVg2oLn5y7yd8duK-VktVXMF-ON?usp=drive_link
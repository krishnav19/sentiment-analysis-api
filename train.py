from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import numpy as np

def main():
    name="distilbert-base-uncased"
    tok=AutoTokenizer.from_pretrained(name)
    ds=load_dataset("imdb")
    train=ds["train"].shuffle(seed=42).select(range(2000))
    test=ds["test"].shuffle(seed=42).select(range(500))
    encode=lambda x: tok(x["text"],truncation=True,max_length=256,padding="max_length")
    model=AutoModelForSequenceClassification.from_pretrained(name,num_labels=2,id2label={0:"NEGATIVE",1:"POSITIVE"})
    trainer=Trainer(model=model,args=TrainingArguments(output_dir="checkpoints",num_train_epochs=3,per_device_train_batch_size=8,report_to="none"),train_dataset=train.map(encode,batched=True),eval_dataset=test.map(encode,batched=True),compute_metrics=lambda p: {"accuracy":float(np.mean(np.argmax(p.predictions,axis=1)==p.label_ids))})
    trainer.train()
    print(trainer.evaluate())
    trainer.save_model("model")
    tok.save_pretrained("model")
if __name__=="__main__":
    main()

import torch
from torch import nn
from transformers import AutoModel

class BaselineModel(nn.Module):
    def __init__(self, model_name="xlm-roberta-base", num_labels=2):
        super(BaselineModel, self).__init__()

        self.encoder = AutoModel.from_pretrained(model_name)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Use CLS token representation
        cls_output = outputs.last_hidden_state[:, 0, :]

        logits = self.classifier(cls_output)

        return logits
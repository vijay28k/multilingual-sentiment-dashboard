import torch
from torch import nn
from transformers import AutoModel


class SelectiveModel(nn.Module):
    def __init__(self, model_name="xlm-roberta-base", hidden_size=256, num_labels=2):
        super(SelectiveModel, self).__init__()

        # XLM-R encoder
        self.encoder = AutoModel.from_pretrained(model_name)

        self.embedding_size = self.encoder.config.hidden_size

        # GRU Selector
        self.selector_gru = nn.GRU(
            input_size=self.embedding_size,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True
        )

        # Token scoring layer
        self.selector_fc = nn.Linear(hidden_size * 2, 1)

        # CNN classifier
        self.conv = nn.Conv1d(
            in_channels=self.embedding_size,
            out_channels=100,
            kernel_size=3,
            padding=1
        )

        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveMaxPool1d(1)

        self.classifier = nn.Linear(100, num_labels)

    def forward(self, input_ids, attention_mask):

        # Get token embeddings
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        token_embeddings = outputs.last_hidden_state  # (B, T, H)

        # GRU selector
        selector_output, _ = self.selector_gru(token_embeddings)

        # Score each token
        scores = self.selector_fc(selector_output)  # (B, T, 1)
        scores = torch.sigmoid(scores)

        # Apply soft selection mask
        selected_embeddings = token_embeddings * scores

        # CNN expects (B, H, T)
        cnn_input = selected_embeddings.permute(0, 2, 1)

        features = self.conv(cnn_input)
        features = self.relu(features)
        features = self.pool(features).squeeze(-1)

        logits = self.classifier(features)

        return logits, scores
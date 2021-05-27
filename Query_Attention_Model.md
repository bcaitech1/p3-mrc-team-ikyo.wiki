## 1. Why
 * BERT 기반의 Model은 각각의 Token 간의 Attention을 통해 Encoding한다.
 * 위 과정에서, Input 내의 질문은 Token Level로 의미가 해석되며, Embedding 내에 Implicit하게 포함될 것이라 생각된다.
 * Encoding 과정에서 질문의 의미가 Implicit 한 것보다, Explicit한 것이 학습 및 추론에 좋을 것이라 가설을 세웠다.

## 2. Reference
 * 아이디어의 구상에 도움을 주었고, 근거를 찾은 Reference는 다음과 같다.
 > [Enriching Pre-trained Language Model with Entity Information for Relation Classification](https://arxiv.org/abs/1905.08284)  
 > [Bidirectional Attention Flow for Machine Comprehension](https://arxiv.org/abs/1611.01603)

## 3. How
 * Token 단위 Attention 대신, Question에 해당하는 Sentence Embedding과의 Attention을 연산하는 Model을 제시했다.
 * `token_type_ids`를 통해 Token이 Question에 해당하는지, Context에 해당하는지 구분한다.
 * Question Sentence에 해당하는 Token의 Embedding을 Pooling or Concatenation하여, Sentence Embedding을 얻고자 했다.
 * Sentence Embedding과 각 Token의 Embedding 간의 Attention 연산을 구현했다.
 > <img alt="architecture" src="https://github.com/TEAM-IKYO/Open-Domain-Question-Answering/blob/main/etc/img/QAModel_architecture.png" width="50%" height="50%">

## 4. Code
``` python
import torch
import numpy as np
from torch import nn, optim
from torch.nn import functional as F
from transformers import AutoTokenizer, AutoModel

class QueryAttentionModel(nn.Module):
    def __init__(self, model_name, model_config, tokenizer_name):
        super().__init__() 
        self.model_name = model_name
        self.model_config = model_config
        self.tokenizer_name = tokenizer_name
        self.backbone = AutoModel.from_pretrained(model_name, config=model_config)
        self.query_layer = nn.Linear(model_config.hidden_size, model_config.hidden_size, bias=True)
        self.query_calssify_layer = nn.Linear(model_config.hidden_size, 6, bias=True)
        self.key_layer = nn.Linear(model_config.hidden_size, model_config.hidden_size, bias=True)
        self.value_layer = nn.Linear(model_config.hidden_size, model_config.hidden_size, bias=True)
        self.gelu = nn.GELU()
        self.drop_out = nn.Dropout(0.7)
        self.classify_layer = nn.Linear(model_config.hidden_size, 2, bias=True)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None, head_mask=None, inputs_embeds=None, start_positions=None, end_positions=None, output_attentions=None, output_hidden_states=None, return_dict=None, question_type=None):
        if "xlm" in self.tokenizer_name:
            outputs = self.backbone(
                input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                head_mask=head_mask,
                inputs_embeds=inputs_embeds,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )

        else:
            outputs = self.backbone(
                input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                position_ids=position_ids,
                head_mask=head_mask,
                inputs_embeds=inputs_embeds,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
        
        sequence_output = outputs[0] # (B * 384 * 1024)

        if not token_type_ids :
            token_type_ids = self.make_token_type_ids(input_ids)
        
        embedded_query = sequence_output * (token_type_ids==0) # 전체 Text 중 query에 해당하는 Embedded Vector만 남김.
        embedded_query = self.query_layer(embedded_query) # Dense Layer를 통과 시킴. (B * max_seq_length * hidden_size)
        embedded_query = torch.mean(embedded_query, 1, keepdim=True) # Query에 해당하는 Token Embedding을 평균냄. (B * 1 * hidden_size)
        query_logits = self.query_calssify_layer(embedded_query.squeeze(1)) # Query의 종류를 예측하는 Branch (B * 6)

        embedded_key = self.key_layer(sequence_output) # (B * max_seq_length * hidden_size)
        embedded_value = self.value_layer(sequence_output) # (B * max_seq_length * hidden_size)

        attention_rate = torch.matmul(embedded_key, torch.transpose(embedded_query, 1, 2)) # Context의 Value Vector와 Quetion의 Query Vector를 사용
        attention_rate = F.softmax(attention_rate, 1) # Question과 Context의 Attention Rate를 구함. (B * max_seq_length * 1)

        logits = embedded_value * attention_rate # Attention Rate를 활용해서 Output 값을 변경함.
        logits = self.gelu(logits) # Activation Function 통과
        logits = self.drop_out(logits) # dropout 통과
        logits = self.classify_layer(logits) # Classifier Layer를 통해 최종 Logit을 얻음.

        start_logits, end_logits = logits.split(1, dim=-1)
        start_logits = start_logits.squeeze(-1)
        end_logits = end_logits.squeeze(-1)

        return {"start_logits" : start_logits, "end_logits" : end_logits, "hidden_states" :  outputs.hidden_states, "attentions" : outputs.attentions, "query_logits" : query_logits} 
    
    def make_token_type_ids(self, input_ids) :
        token_type_ids = []
        for i, input_id in enumerate(input_ids):
            sep_idx = np.where(input_id.cpu().numpy() == self.sep_token_id)
            token_type_id = [0]*sep_idx[0][0] + [1]*(len(input_id)-sep_idx[0][0])
            token_type_ids.append(token_type_id)
        return torch.tensor(token_type_ids).cuda()
```
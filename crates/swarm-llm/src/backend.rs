use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum LlmError {
    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),

    #[error("API error: status={status}, message={message}")]
    Api { status: u16, message: String },

    #[error("Parse error: {0}")]
    Parse(String),

    #[error("No tool call in response")]
    NoToolCall,

    #[error("Rate limited")]
    RateLimited,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmPrompt {
    pub system: String,
    pub user_message: String,
    pub tool_schema: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenUsage {
    pub input_tokens: u32,
    pub output_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmResponse {
    pub raw: String,
    pub tool_call: Option<serde_json::Value>,
    pub usage: TokenUsage,
}

#[async_trait]
pub trait LlmBackend: Send + Sync {
    async fn complete(&self, prompt: LlmPrompt) -> Result<LlmResponse, LlmError>;
}

pub struct AnthropicBackend {
    client: reqwest::Client,
    api_key: String,
    pub model: String,
    pub max_tokens: u32,
}

impl AnthropicBackend {
    pub fn new(api_key: String) -> Self {
        Self {
            client: reqwest::Client::new(),
            api_key,
            model: "claude-sonnet-4-6".to_string(),
            max_tokens: 1024,
        }
    }

    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = max_tokens;
        self
    }
}

#[async_trait]
impl LlmBackend for AnthropicBackend {
    async fn complete(&self, prompt: LlmPrompt) -> Result<LlmResponse, LlmError> {
        let mut body = serde_json::json!({
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": prompt.system,
            "messages": [
                {
                    "role": "user",
                    "content": prompt.user_message
                }
            ]
        });

        // If tool schema is provided, add it as a tool and force tool_choice
        if let Some(schema) = &prompt.tool_schema {
            body["tools"] = serde_json::json!([schema]);
            body["tool_choice"] = serde_json::json!({
                "type": "tool",
                "name": schema.get("name").and_then(|n| n.as_str()).unwrap_or("issue_swarm_intervention")
            });
        }

        let response = self
            .client
            .post("https://api.anthropic.com/v1/messages")
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", "2023-06-01")
            .header("content-type", "application/json")
            .json(&body)
            .send()
            .await?;

        let status = response.status().as_u16();
        if status == 429 {
            return Err(LlmError::RateLimited);
        }

        let resp_json: serde_json::Value = response.json().await?;

        if status >= 400 {
            let message = resp_json
                .get("error")
                .and_then(|e| e.get("message"))
                .and_then(|m| m.as_str())
                .unwrap_or("Unknown error")
                .to_string();
            return Err(LlmError::Api { status, message });
        }

        let usage = TokenUsage {
            input_tokens: resp_json
                .get("usage")
                .and_then(|u| u.get("input_tokens"))
                .and_then(|t| t.as_u64())
                .unwrap_or(0) as u32,
            output_tokens: resp_json
                .get("usage")
                .and_then(|u| u.get("output_tokens"))
                .and_then(|t| t.as_u64())
                .unwrap_or(0) as u32,
        };

        // Extract tool call if present
        let tool_call = resp_json
            .get("content")
            .and_then(|c| c.as_array())
            .and_then(|arr| {
                arr.iter().find(|block| {
                    block.get("type").and_then(|t| t.as_str()) == Some("tool_use")
                })
            })
            .and_then(|block| block.get("input"))
            .cloned();

        // Extract raw text
        let raw = resp_json
            .get("content")
            .and_then(|c| c.as_array())
            .and_then(|arr| {
                arr.iter().find(|block| {
                    block.get("type").and_then(|t| t.as_str()) == Some("text")
                })
            })
            .and_then(|block| block.get("text"))
            .and_then(|t| t.as_str())
            .unwrap_or("")
            .to_string();

        Ok(LlmResponse { raw, tool_call, usage })
    }
}

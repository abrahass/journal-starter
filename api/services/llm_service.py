import os
import json
import re
from datetime import datetime, timezone
from typing import Optional

# TODO: Import your chosen LLM SDK
# from openai import OpenAI
# import anthropic
import boto3
from botocore.exceptions import ClientError
# from google.cloud import aiplatform


async def analyze_journal_entry(entry_id: str, entry_text: str) -> dict:
    """
    Analyze a journal entry using AWS Bedrock.
    
    AWS credentials are automatically picked up by boto3 from:
    1. Environment variables (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY)
    2. AWS credentials file (~/.aws/credentials) - if mounted
    3. IAM role (if running on EC2/ECS/Lambda)
    
    Args:
        entry_id: The ID of the journal entry being analyzed
        entry_text: The combined text of the journal entry (work + struggle + intention)
    
    Returns:
        dict with keys:
            - entry_id: ID of the analyzed entry
            - sentiment: "positive" | "negative" | "neutral"
            - summary: 2 sentence summary of the entry
            - topics: list of 2-4 key topics mentioned
            - created_at: timestamp when the analysis was created
    """
    # Get AWS region from environment variable (production best practice)
    # Falls back to us-east-1 if not set
    aws_region = os.getenv("AWS_REGION", "us-east-1")
    
    # Create a Bedrock Runtime client
    # boto3 automatically uses credentials from environment variables:
    # - AWS_ACCESS_KEY_ID
    # - AWS_SECRET_ACCESS_KEY
    # - AWS_SESSION_TOKEN (if using temporary credentials)
    client = boto3.client("bedrock-runtime", region_name=aws_region)

    # Set the model ID, e.g., Amazon Nova Lite.
    model_id = os.getenv("AWS_BEDROCK_MODEL_ID", "amazon.nova-lite-v1:0")

    # Start a conversation
    conversation = [
        {
            "role": "user",
            "content": [{
                "text": (
                    "You are a helpful assistant that analyzes journal entries and provides a sentiment, confidence "
                    "key topics, and summary. Analyze the entry within <entry> tags and respond in this JSON format:\n"
                    "{\n"
                    '  "sentiment": "positive" | "negative" | "neutral",\n'
                    '  "confidence": 0-100,\n'
                    '  "key_topics": ["topic1", "topic2"],\n'
                    '  "summary": "2 sentence summary"\n'
                    "}"
                )
            }],
        },
        {
            "role": "user",
            "content": [{"text": f"<entry>{entry_text}</entry>"}],
        }
    ]



    try:
        # Send the message to the model, using a basic inference configuration.
        response = client.converse(
            modelId=model_id,
            messages=conversation,
            inferenceConfig={"maxTokens": 512, "temperature": 0.5, "topP": 0.9},
        )

        # Extract and parse the response text.
        response_text = response["output"]["message"]["content"][0]["text"]
        print(response_text)
        
        # Strip markdown code blocks if present (```json ... ```)
        cleaned_text = response_text.strip()
        if cleaned_text.startswith("```"):
            # Find the JSON content between the code block markers
            # Remove opening ```json or ```
            cleaned_text = re.sub(r'^```(?:json)?\s*\n?', '', cleaned_text, flags=re.MULTILINE)
            # Remove closing ```
            cleaned_text = re.sub(r'\n?```\s*$', '', cleaned_text, flags=re.MULTILINE)
            cleaned_text = cleaned_text.strip()
        
        # Parse the JSON response from the LLM
        try:
            analysis_data = json.loads(cleaned_text)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse LLM response as JSON: {e}. Response text: {response_text[:200]}")
        
        # Build the response dict with required fields
        result = {
            "entry_id": entry_id,
            "sentiment": analysis_data.get("sentiment", "neutral"),
            "summary": analysis_data.get("summary", ""),
            "topics": analysis_data.get("key_topics", []),  # Map key_topics to topics
            "created_at": datetime.now(timezone.utc).isoformat()
        }
        
        return result

    except ClientError as e:
        error_msg = f"Failed to invoke AWS Bedrock model '{model_id}': {str(e)}"
        print(f"ERROR: {error_msg}")
        raise ValueError(error_msg) from e
    except Exception as e:
        error_msg = f"Unexpected error during journal analysis: {str(e)}"
        print(f"ERROR: {error_msg}")
        raise ValueError(error_msg) from e
    """
    Analyze a journal entry using your chosen LLM API.
    
    Args:
        entry_id: The ID of the journal entry being analyzed
        entry_text: The combined text of the journal entry (work + struggle + intention)
    
    Returns:
        dict with keys:
            - entry_id: ID of the analyzed entry
            - sentiment: "positive" | "negative" | "neutral"
            - summary: 2 sentence summary of the entry
            - topics: list of 2-4 key topics mentioned
            - created_at: timestamp when the analysis was created
    
    TODO: Implement this function using your chosen LLM provider.
    See the Learn to Cloud curriculum for guidance on:
    - Setting up your LLM API client
    - Crafting effective prompts
    - Handling structured JSON output
    """
    raise NotImplementedError(
        "Implement this function using your chosen LLM API. "
        "See the Learn to Cloud curriculum for guidance."
    )

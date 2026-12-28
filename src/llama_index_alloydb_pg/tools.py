# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Any, Optional, Union

from llama_index.core.tools.tool_spec.base import BaseToolSpec
from sqlalchemy import text as sql_text

from .engine import AlloyDBEngine

# google_ml.* are the documented ai.* functions, as in langchain-google-alloydb-pg.
_SENTIMENT_QUERY = (
    "SELECT google_ml.analyze_sentiment(CAST(:text AS TEXT),"
    " CAST(:model_id AS VARCHAR)) AS result"
)
_SUMMARIZE_QUERY = (
    "SELECT google_ml.summarize(CAST(:text AS TEXT),"
    " CAST(:instructions AS TEXT), CAST(:model_id AS VARCHAR)) AS result"
)
_IF_QUERY = (
    "SELECT google_ml.if(CAST(:condition AS TEXT),"
    " CAST(:model_id AS VARCHAR)) AS result"
)
# Valid output_mode values and 2D category entry size ([label, description])
# for google_ml.classify (https://cloud.google.com/alloydb/docs/ai/classify-text).
_CLASSIFY_OUTPUT_MODES = ("single", "multi")
_CATEGORY_PAIR_LENGTH = 2
_CategoriesType = Union[list[str], list[list[str]]]


class AlloyDBToolSpec(BaseToolSpec):
    """Tools that run AlloyDB AI functions in the database.

    ``AlloyDBToolSpec(engine).to_tool_list()`` returns one ``FunctionTool``
    per function, each with a native async path, ready for an agent such as
    ``FunctionAgent``. Requires AlloyDB for PostgreSQL 17 or later with the
    ``google_ml_integration`` extension 1.5.7 or later and the
    ``google_ml_integration.enable_ai_query_engine`` and
    ``google_ml_integration.enable_preview_ai_functions`` flags on. See
    https://cloud.google.com/alloydb/docs/ai/analyze-sentiment.

    Args:
        engine (AlloyDBEngine): Connection pool to the AlloyDB database.
        model_id (Optional[str]): ID of the model the AI functions use. If
            None, the database uses the model named by its
            ``google_ml_integration.default_llm_model`` flag. Defaults to None.

    Raises:
        ValueError: If ``model_id`` is empty or blank.
    """

    spec_functions = [
        ("analyze_sentiment", "aanalyze_sentiment"),
        ("summarize", "asummarize"),
        ("evaluate_condition", "aevaluate_condition"),
        ("classify", "aclassify"),
    ]

    def __init__(self, engine: AlloyDBEngine, model_id: Optional[str] = None) -> None:
        if model_id is not None and not model_id.strip():
            raise ValueError("model_id must be a non-empty string.")
        self._engine = engine
        self._model_id = model_id

    async def __afetch(self, function: str, query: str, params: dict[str, Any]) -> Any:
        # Run an AI function query and return its result, which can't be NULL.
        params = {**params, "model_id": self._model_id}
        async with self._engine._pool.connect() as conn:
            result = await conn.execute(sql_text(query), params)
            value = result.mappings().one()["result"]
        if value is None:
            raise ValueError(f"google_ml.{function} returned NULL.")
        return value

    async def __aanalyze_sentiment(self, text: str) -> str:
        if not text.strip():
            raise ValueError("text must be a non-empty string.")
        return await self.__afetch(
            "analyze_sentiment", _SENTIMENT_QUERY, {"text": text}
        )

    async def __asummarize(self, text: str, instructions: Optional[str]) -> str:
        if not text.strip():
            raise ValueError("text must be a non-empty string.")
        return await self.__afetch(
            "summarize", _SUMMARIZE_QUERY, {"text": text, "instructions": instructions}
        )

    async def __aevaluate_condition(self, condition: str) -> bool:
        if not condition.strip():
            raise ValueError("condition must be a non-empty string.")
        return await self.__afetch("if", _IF_QUERY, {"condition": condition})

    async def __aclassify(
        self,
        text: str,
        categories: _CategoriesType,
        output_mode: Optional[str],
        examples: Optional[str],
    ) -> str:
        if not text.strip():
            raise ValueError("text must be a non-empty string.")
        if not categories:
            raise ValueError("categories must be a non-empty list.")
        if all(isinstance(item, str) for item in categories):
            for item in categories:
                if isinstance(item, str) and not item.strip():
                    raise ValueError("categories entry must be a non-empty string.")
        elif all(isinstance(item, list) for item in categories):
            for pair in categories:
                if isinstance(pair, list):
                    if len(pair) != _CATEGORY_PAIR_LENGTH:
                        raise ValueError(
                            "Each category entry in a 2D list must be a"
                            " [label, description] pair."
                        )
                    if not pair[0].strip() or not pair[1].strip():
                        raise ValueError(
                            "category label and description must be non-empty strings."
                        )
        else:
            raise ValueError(
                "categories must be a list of labels or a list of"
                " [label, description] pairs."
            )
        if output_mode is not None and output_mode not in _CLASSIFY_OUTPUT_MODES:
            raise ValueError(
                f"output_mode must be one of {_CLASSIFY_OUTPUT_MODES},"
                f" got {output_mode!r}."
            )
        if examples is not None and not examples.strip():
            raise ValueError("examples must be a non-empty string.")
        query = (
            "SELECT google_ml.classify("
            "input => CAST(:text AS TEXT), "
            "categories => CAST(:categories AS TEXT[]), "
            "model_id => CAST(:model_id AS VARCHAR)"
        )
        params: dict[str, Any] = {"text": text, "categories": categories}
        if output_mode is not None:
            query += ", output_mode => CAST(:output_mode AS VARCHAR)"
            params["output_mode"] = output_mode
        if examples is not None:
            query += ", examples => CAST(:examples AS TEXT)"
            params["examples"] = examples
        query += ") AS result"
        return await self.__afetch("classify", query, params)

    def analyze_sentiment(self, text: str) -> str:
        """Classify the sentiment of a text as positive, negative or neutral.

        Args:
            text (str): The text to analyze, such as a review or a message.

        Returns:
            str: "positive", "negative" or "neutral".

        Raises:
            ValueError: If ``text`` is blank or the model gives no answer.
        """
        return self._engine._run_as_sync(self.__aanalyze_sentiment(text))

    async def aanalyze_sentiment(self, text: str) -> str:
        """Classify the sentiment of a text as positive, negative or neutral.

        Args:
            text (str): The text to analyze, such as a review or a message.

        Returns:
            str: "positive", "negative" or "neutral".

        Raises:
            ValueError: If ``text`` is blank or the model gives no answer.
        """
        return await self._engine._run_as_async(self.__aanalyze_sentiment(text))

    def summarize(self, text: str, *, instructions: Optional[str] = None) -> str:
        """Summarize a text, such as an article or a set of reviews.

        Args:
            text (str): The text to summarize.
            instructions (Optional[str]): Extra instructions for the summary,
                for example "Use three bullet points". Defaults to None.

        Returns:
            str: The summary, as the model returned it. It is often wrapped
            in double quotes.

        Raises:
            ValueError: If ``text`` is blank or the model gives no answer.
        """
        return self._engine._run_as_sync(self.__asummarize(text, instructions))

    async def asummarize(self, text: str, *, instructions: Optional[str] = None) -> str:
        """Summarize a text, such as an article or a set of reviews.

        Args:
            text (str): The text to summarize.
            instructions (Optional[str]): Extra instructions for the summary,
                for example "Use three bullet points". Defaults to None.

        Returns:
            str: The summary, as the model returned it. It is often wrapped
            in double quotes.

        Raises:
            ValueError: If ``text`` is blank or the model gives no answer.
        """
        return await self._engine._run_as_async(self.__asummarize(text, instructions))

    def evaluate_condition(self, condition: str) -> bool:
        """Decide whether a natural-language condition is true or false.

        Args:
            condition (str): A yes or no question or a statement that includes
                the text it is about, for example "Does the review 'The
                battery died in a day' complain about the battery?".

        Returns:
            bool: True if the condition holds, otherwise False.

        Raises:
            ValueError: If ``condition`` is blank or the model gives no answer.
        """
        return self._engine._run_as_sync(self.__aevaluate_condition(condition))

    async def aevaluate_condition(self, condition: str) -> bool:
        """Decide whether a natural-language condition is true or false.

        Args:
            condition (str): A yes or no question or a statement that includes
                the text it is about, for example "Does the review 'The
                battery died in a day' complain about the battery?".

        Returns:
            bool: True if the condition holds, otherwise False.

        Raises:
            ValueError: If ``condition`` is blank or the model gives no answer.
        """
        return await self._engine._run_as_async(self.__aevaluate_condition(condition))

    def classify(
        self,
        text: str,
        categories: _CategoriesType,
        *,
        output_mode: Optional[str] = None,
        examples: Optional[str] = None,
    ) -> str:
        """Classify a text into one or more predefined categories.

        Requires AlloyDB for PostgreSQL 18 or later with the
        ``google_ml_integration`` extension 1.6.1 or later and the
        ``google_ml_integration.enable_ai_query_engine`` flag on.

        Args:
            text (str): The text to classify.
            categories (Union[list[str], list[list[str]]]): Category labels or
                ``[label, description]`` pairs.
            output_mode (Optional[str]): Classification mode, ``"single"`` or
                ``"multi"``. Defaults to None (server default ``"single"``).
            examples (Optional[str]): Optional JSON string of few-shot
                examples. Defaults to None.

        Returns:
            str: The classification label, or comma-separated labels in
            ``"multi"`` mode.

        Raises:
            ValueError: If ``text`` or ``examples`` is blank, ``categories``
                is empty or invalid, ``output_mode`` is unsupported, or the
                model gives no answer.
            sqlalchemy.exc.DBAPIError: Database errors are raised unchanged.
        """
        return self._engine._run_as_sync(
            self.__aclassify(text, categories, output_mode, examples)
        )

    async def aclassify(
        self,
        text: str,
        categories: _CategoriesType,
        *,
        output_mode: Optional[str] = None,
        examples: Optional[str] = None,
    ) -> str:
        """Classify a text into one or more predefined categories.

        Requires AlloyDB for PostgreSQL 18 or later with the
        ``google_ml_integration`` extension 1.6.1 or later and the
        ``google_ml_integration.enable_ai_query_engine`` flag on.

        Args:
            text (str): The text to classify.
            categories (Union[list[str], list[list[str]]]): Category labels or
                ``[label, description]`` pairs.
            output_mode (Optional[str]): Classification mode, ``"single"`` or
                ``"multi"``. Defaults to None (server default ``"single"``).
            examples (Optional[str]): Optional JSON string of few-shot
                examples. Defaults to None.

        Returns:
            str: The classification label, or comma-separated labels in
            ``"multi"`` mode.

        Raises:
            ValueError: If ``text`` or ``examples`` is blank, ``categories``
                is empty or invalid, ``output_mode`` is unsupported, or the
                model gives no answer.
            sqlalchemy.exc.DBAPIError: Database errors are raised unchanged.
        """
        return await self._engine._run_as_async(
            self.__aclassify(text, categories, output_mode, examples)
        )

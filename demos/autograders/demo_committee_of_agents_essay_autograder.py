# <NOT_REVIEWED>
# demo_committee_of_agents_essay_autograder.py

"""
Multi-Agent AI Essay Autograder with RAG

Purpose:
This script provides a powerful, automated tool for grading student essays,
designed to save educators time and increase grading consistency. It can
process a batch of essays in .docx, .pdf, or .txt format, evaluating
each one against a custom, user-provided rubric.

Who is this for?
This tool is for college-level educators, teaching assistants, or any instructor
who needs to grade a large number of subjective papers and wants to leverage
AI to streamline the process while maintaining high standards of fairness and
transparency.

How It Works: A Grading Committee of AI Agents

This script uses a multi-agent system to mimic the collaborative process of a
human grading committee. Instead of one AI trying to do everything, we have a
team of specialists, each with a distinct role. The team wiring is the
workers-as-tools pattern: every specialist is an ordinary stateless
SimpleAgent wrapped in a plain WorkerAgentTool, and the manager is a plain
SimpleAgent built by build_worker_manager whose tools ARE the committee. The
manager model reads each worker's job from its tool description in the
rendered tool catalog and decides the delegation order itself, guided by the
workflow in its prompt. A delegation turn is an ordinary ToolCallBatch, so
the side-effect-aware executor applies: every reviewer here is declared
READ_ONLY (they read, analyze and retrieve; nothing mutates state), which
means independent delegations issued in one turn - the fact check and the
style check, for example - can run concurrently instead of strictly one
after another.

The case folder:
Each essay is graded in a case folder of its own, a temporary directory the
demo fills before the committee starts: essay.txt (the essay's text, from a
.docx, .pdf or .txt file) and rubric.txt. Every tool of the committee is
rooted at that folder and names its files by relative path, so no model
ever copies the essay or a review into a tool input. Each review a seat
returns is filed into reviews/ as soon as its delegation returns, read off
the event bus from the typed result the call carried, and the grading tool
reads the rubric, the essay and the reviews from those files.

The committee:

1. The grading manager (the lead instructor):
   - A plain SimpleAgent over the committee tools; no special orchestrator
     class. Its subtasks name the files of the case folder a seat reads.

2. content_analyst (the subject matter expert):
   - Reads the essay, the rubric and the reviews filed before it, and
     analyzes the strength of arguments, the quality of evidence, and the
     depth of analysis. Filed as reviews/content.txt.

3. fact_checker (the research assistant - RAG powered):
   - When provided with course materials (lecture notes, textbooks), this
     agent uses Retrieval-Augmented Generation (RAG) to verify the factual
     accuracy of claims made in the essay against the provided context.
     This ensures the grading is grounded in the course's specific
     knowledge. Filed as reviews/fact_check.txt; with no course materials
     the demo files that no claims were checked.

4. clarity_style_checker (the writing tutor):
   - Evaluates the mechanics of the writing: grammar, spelling, sentence
     structure, clarity, and overall style. It ignores the content's
     accuracy to focus purely on communication quality. Filed as
     reviews/style.txt.

5. rubric_aligner (the detail-oriented TA):
   - This is the key to fair and consistent grading: the
     grade_essay_from_rubric tool itself, rooted at the case folder and
     registered with the manager directly. It fills out a structured JSON
     form from the files the manager names (the rubric, the essay and every
     review), which forces the AI to justify every point awarded, and a
     review not filed yet is refused, typed, so the manager delegates it.

What it shows:
  - A plain WorkerAgentTool adapts each reviewer into a typed tool; the
    tool description is what the manager model reads to choose a worker.
  - build_worker_manager is pure wiring: the manager is an ordinary
    SimpleAgent with a batch-capable planner over the committee tools.
  - READ_ONLY side-effect declarations let independent analyses
    (fact-checking and style-checking) overlap when the manager delegates
    them together in one turn; a mutating worker would keep the
    conservative EXTERNAL default and act as a sequential barrier.
  - Workers stay ordinary stateless SimpleAgents with their own planners
    and tools - the same agents you would build standalone.
  - Each seat has its own event bus, and the demo prints every tool call,
    every planner parse error (with the raw model output) and every loop
    guard per seat, so a run shows who did what.

The manager is driven by a real local model, so the delegation order is the
model's own decision each run; the workflow in the prompt guides it, and an
imperfect run still produces a report.

How to run it

The demo runs out of the box. With no arguments it grades its built-in
samples: three short essays on climate change and food security (one
excellent, one average, one poor), a rubric, and two course-material
texts (lecture notes and a textbook excerpt) that the fact checker
searches through RAG. It writes them to a temporary folder at start-up,
prints where, and removes them when the run ends:

    python demos/autograders/demo_committee_of_agents_essay_autograder.py

The grade reports go to demos/outputs/essay_autograder/ unless --output
names another folder.

To grade your own files, give a folder of essays (.docx, .pdf or .txt) and
a rubric text file that lists each criterion with its point value, for
example:

    - Thesis Statement (15 points): Must be clear, arguable, and located
      in the introduction.
    - Argument and Evidence (40 points): Arguments must be well-supported
      with specific, relevant evidence. Claims should be factually accurate.

    python demos/autograders/demo_committee_of_agents_essay_autograder.py --essays essays_to_grade/ --rubric grading_rubric.txt --output graded_essays/

A folder of course materials (lecture notes, textbook chapters as .txt,
.pdf and so on) is optional; it adds the RAG-powered fact checker to the
committee:

    python demos/autograders/demo_committee_of_agents_essay_autograder.py --essays essays_to_grade/ --rubric grading_rubric.txt --course-materials course_materials/

The demo writes one .txt grade report per essay to the output folder.
"""

import argparse
import asyncio
import json
import os
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

# The helpers both committee demos share. A script's own folder is on the
# import path, so the demo imports autograder_common.py beside it by name.
from autograder_common import (
    CaseClerk,
    assistant_turn,
    create_agent,
    format_report,
    score_line,
    show_schedule,
    watch_seat,
)

from fairlib import (
    AbstractChatModel,
    AbstractTool,
    AgentEventBus,
    ChromaDBVectorStore,
    DocumentProcessor,
    Example,
    FairlibError,
    GradeEssayFromRubricTool,
    HuggingFaceAdapter,
    LongTermMemory,
    PromptBuilder,
    RAGQueryTool,
    ReadFileTool,
    RoleDefinition,
    SentenceTransformerEmbedder,
    SideEffect,
    SimpleAgent,
    SimpleRetriever,
    ToolBatchScheduledEvent,
    ToolCallPostEvent,
    WorkerAgentTool,
    build_worker_manager,
)

# The files of one essay's case folder.
ESSAY_FILE = "essay.txt"
RUBRIC_FILE = "rubric.txt"

# Each reviewer's report is filed under the name of the seat that wrote it.
REVIEW_FILES = {
    "fact_checker": "reviews/fact_check.txt",
    "clarity_style_checker": "reviews/style.txt",
    "content_analyst": "reviews/content.txt",
}

# The grading tool's input: the five files it grades from.
GRADE_INPUT = {
    "rubric_file": RUBRIC_FILE,
    "essay_file": ESSAY_FILE,
    "content_feedback_file": REVIEW_FILES["content_analyst"],
    "style_feedback_file": REVIEW_FILES["clarity_style_checker"],
    "fact_check_results_file": REVIEW_FILES["fact_checker"],
}

# The grade reports land in demos/outputs/essay_autograder/ unless --output
# names another folder. This file sits in demos/autograders/, so the demos
# folder is one level above its own.
DEMOS_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = DEMOS_DIR / "outputs" / "essay_autograder"

# The built-in samples the demo grades when it is given no files of its own:
# a rubric, three short essays of clearly different quality, and the two
# course-material texts the fact checker searches.
SAMPLE_RUBRIC = """Essay Grading Rubric: Climate Change and Food Security

TOTAL POINTS: 100

1. Thesis and structure (20 points)
   - Clear, specific, arguable thesis in the introduction (10 pts)
   - Structure supports the thesis; the conclusion reinforces it (10 pts)
2. Content knowledge and accuracy (25 points)
   - Accurately describes climate impacts on agriculture (10 pts)
   - Correctly cites statistics, including IPCC findings (10 pts)
   - Uses at least three concepts from the course materials (5 pts)
3. Evidence and analysis (25 points)
   - Specific, relevant examples (10 pts)
   - Critical thinking: causes, trade-offs and limits (15 pts)
4. Depth (15 points)
   - Environmental, social and economic dimensions, including equity (10 pts)
   - Discusses both impacts and solutions (5 pts)
5. Writing quality (10 points)
   - Grammar, spelling, paragraphing and academic tone (10 pts)
6. Citations (5 points)
   - Cites its sources (5 pts)

GRADE SCALE: A 90-100, B 80-89, C 70-79, D 60-69, F 0-59.
"""

SAMPLE_ESSAYS = {
    "student1_excellent.txt": """Climate Change and Global Food Security

Climate change is no longer a distant risk to agriculture: it is already
reducing harvests, and its burden falls hardest on the people least
responsible for it. This essay argues that protecting food security needs
both rapid adaptation in farming and climate finance aimed at the most
vulnerable producers.

The IPCC Sixth Assessment Report (2021) finds that global surface
temperature rose by about 1.09 C between 1850-1900 and 2011-2020, and that
agricultural regions are warming about 1.5 times faster than the global
average. Heat stress cuts photosynthesis efficiency by up to 40 percent.
Zhao et al. (2017) estimate that each degree of warming lowers global
wheat yields by 6.0 percent and maize yields by 7.4 percent, and under the
intermediate SSP2-4.5 scenario yields could fall 10-25 percent by 2050.
The damage is already visible: parts of Sub-Saharan Africa show yield
losses of about 20 percent, and South Asian monsoon variability rose by 40
percent between 2015 and 2020.

The burden is unequal. About 2 billion smallholder farmers produce 80
percent of the food in Asia and Sub-Saharan Africa, yet they lack credit,
irrigation and insurance. Women are 43 percent of the agricultural labor
force in developing countries but own only 10-20 percent of the land. The
average person in Sub-Saharan Africa emits 0.8 tonnes of CO2 a year against
16.2 tonnes for the average American, which makes this a question of
climate justice.

Climate-smart agriculture, built on productivity, adaptation and
mitigation, offers a way forward: drought-tolerant varieties raise yields
by 20-30 percent under stress. Its limit is money. Adaptation in
developing countries needs about $80 billion a year, while agricultural
climate finance is near $10 billion, and inaction may cost $1.5 trillion in
lost agricultural GDP by 2050.

In conclusion, warming, erratic rainfall and inequality together threaten
food security. The tools to adapt exist, but they protect the vulnerable
only if finance and policy reach smallholders, and women farmers above
all, first.

References: IPCC (2021), Sixth Assessment Report. Zhao, C. et al. (2017),
PNAS 114(35). Course textbook, Chapter 12.
""",
    "student2_average.txt": """Climate Change and Food Security Essay

Climate change is a major problem that affects food security. This essay
will discuss how climate change impacts food production and what can be
done about it.

Temperatures are rising, which makes it harder to grow crops like wheat
and corn. When it gets too hot, plants do not grow well. Rainfall is also
changing: some places get more rain and others have droughts, so farmers
cannot plan when to plant. Extreme weather such as floods and heatwaves can
destroy a harvest in days.

Many countries already feel these effects. In Bangladesh, rising seas push
salt water into rice fields. Africa is especially vulnerable because many
farms depend on rain instead of irrigation, so when the rain fails, crops
fail and people go hungry.

There are several solutions. Scientists are breeding crops that resist
heat and drought, and drip irrigation uses water more efficiently.
Governments should give farmers money, training and weather information.
Rich countries should also help poorer countries, since those countries
are the most vulnerable.

In conclusion, climate change threatens food security through heat,
changing rainfall and extreme weather, but solutions exist. We must act
quickly, or millions of people could face hunger.
""",
    "student3_poor.txt": """Essay on Climate and Food

Climate change is bad for growing food. The weather is getting weird and
farmers dont know what to do anymore.

First of all its getting hotter everywhere. Plants need water and sun but
now theres to much sun and not enough water in alot of places. My uncle
who is a farmer says its harder to grow things now. Scientists say the
temperature is going up by alot of degrees and this kills the plants.

Rain is another big issue that effects farming. Sometimes it rains to much
and sometimes it doesnt rain at all. Poor countries cant deal with this
because they dont have money.

The government should give farmers money. Also everyone needs to stop
polluting. If we dont do something soon many people will starve.
""",
}

SAMPLE_COURSE_MATERIALS = {
    "lecture_notes_climate.txt": """Lecture 10: Climate Change and Agricultural Systems

1. Temperature and crop physiology
- Optimal ranges: wheat 15-20 C, rice 20-30 C, maize 18-27 C.
- Heat stress reduces photosynthesis efficiency by up to 40 percent.

2. IPCC Sixth Assessment Report (2021)
- Global surface temperature rose by 1.09 C (0.95-1.20 C) from 1850-1900
  to 2011-2020.
- Agricultural regions are warming at 1.5 times the global average.
- Projected yield reductions of 10-25 percent by 2050 under SSP2-4.5.

3. Regional vulnerability
- Sub-Saharan Africa: 20 percent yield reduction already observed in some
  regions.
- South Asia: 40 percent increase in monsoon variability (2015-2020).

4. Adaptation
- Climate-smart agriculture has three pillars: productivity, adaptation
  and mitigation.
- Drought-tolerant varieties show 20-30 percent yield improvement under
  stress.

5. Economics
- Agricultural adaptation in developing countries needs $80 billion a year;
  current agricultural climate finance is about $10 billion a year.
- Cost of inaction: $1.5 trillion in lost agricultural GDP by 2050.
""",
    "textbook_excerpt.txt": """Chapter 12: Food Security in a Changing Climate

Smallholder farmers, who number about 2 billion and produce 80 percent of
the food in Asia and Sub-Saharan Africa, are the population most at risk
from climate-induced agricultural disruption.

Women make up 43 percent of the agricultural labor force in developing
countries but own only 10-20 percent of agricultural land, which limits
their access to credit, extension services and adaptation technology.
During food crises, women and girls often reduce consumption first.

Climate justice: those least responsible for emissions bear the most
impact. The average person in Sub-Saharan Africa emits 0.8 tonnes of CO2 a
year, compared to 16.2 tonnes for the average American.
""",
}


def write_samples(folder: Path) -> Tuple[Path, Path, Path]:
    """Write the built-in samples into folder; return the essays, rubric and course-materials paths."""
    essays = folder / "essays_to_grade"
    materials = folder / "course_materials"
    for subfolder, files in (
        (essays, SAMPLE_ESSAYS),
        (materials, SAMPLE_COURSE_MATERIALS),
    ):
        subfolder.mkdir()
        for name, text in files.items():
            (subfolder / name).write_text(text, encoding="utf-8")
    rubric = folder / "grading_rubric.txt"
    rubric.write_text(SAMPLE_RUBRIC, encoding="utf-8")
    return essays, rubric, materials


def setup_knowledge_base(materials_path: str) -> Optional[LongTermMemory]:
    """Index the course materials under materials_path for the fact checker.

    The folder is chunked with DocumentProcessor and embedded into an
    in-memory ChromaDB collection (the rag extra). A folder that holds no
    document DocumentProcessor reads gives None, said on stdout, and the
    essay demo then grades without its fact checker. Any other failure, such
    as a missing extra or an embedder that cannot load, is raised.
    """
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    print(f"Building the course knowledge base from {materials_path}")
    documents = DocumentProcessor().load_documents_from_folder(materials_path)
    if not documents:
        print(
            f"No course materials found in {materials_path}; "
            "grading without the fact checker."
        )
        return None
    client = chromadb.Client(ChromaSettings(anonymized_telemetry=False))
    store = ChromaDBVectorStore(
        embedder=SentenceTransformerEmbedder(),
        client=client,
        collection_name="course_kb",
    )
    store.add_documents(documents)
    print(f"Knowledge base ready: {len(documents)} chunks.")
    return LongTermMemory(store)


def write_case_folder(case: Path, essay: str, rubric: str, fact_checked: bool) -> None:
    """Fill one essay's case folder with the files the committee reads.

    Without course materials there is no fact checker, so its review file
    is written now, saying no claims were checked.
    """
    (case / ESSAY_FILE).write_text(essay, encoding="utf-8")
    (case / RUBRIC_FILE).write_text(rubric, encoding="utf-8")
    if not fact_checked:
        (case / "reviews").mkdir()
        (case / REVIEW_FILES["fact_checker"]).write_text(
            "No course materials were provided, so no claims were checked.",
            encoding="utf-8",
        )


def build_committee(
    llm: AbstractChatModel,
    case: Path,
    clerk: CaseClerk,
    knowledge_base: Optional[LongTermMemory],
) -> SimpleAgent:
    """Build the manager over the committee, every tool rooted at the case folder."""
    # Each reviewer is an ordinary stateless SimpleAgent that reads the case
    # folder with read_file; wrapping one in a WorkerAgentTool puts it on
    # the manager's roster, and the manager model reads the description.
    # Every reviewer is READ_ONLY - they read, retrieve and analyze, but
    # mutate nothing - which is the declaration that lets independent
    # delegations issued in one manager turn run concurrently. A reviewer
    # that wrote files or updated a gradebook would keep WorkerAgentTool's
    # conservative EXTERNAL default and run as a sequential barrier instead.
    committee: List[AbstractTool] = []

    # The fact checker sits on the committee only when course materials
    # were given.
    if knowledge_base:
        fact_checker = create_agent(
            llm,
            "A research assistant. Read the essay the subtask names with "
            "read_file, pick its three to five central factual claims and "
            "verify each with one 'search_knowledge_base' query against the "
            "course materials. Then give, as your final answer, a verdict per "
            "claim: supported, contradicted, or not covered by the materials.",
            [
                ReadFileTool(case),
                RAGQueryTool(SimpleRetriever(knowledge_base.vector_store)),
            ],
            watch_seat(AgentEventBus(), "fact_checker"),
        )
        committee.append(
            WorkerAgentTool(
                fact_checker,
                name="fact_checker",
                description=(
                    "Delegate fact-checking to a research assistant who reads "
                    "an essay of the case folder and verifies its claims "
                    "against the course materials via RAG retrieval. Name the "
                    "essay in the subtask. The review is filed as "
                    f"{REVIEW_FILES['fact_checker']}."
                ),
                side_effect=SideEffect.READ_ONLY,
            )
        )

    content_analyst = create_agent(
        llm,
        "A university professor. Read the files the subtask names with "
        "read_file: the essay, the rubric and any committee reviews. Judge the "
        "essay's content critically against the rubric: the strength of the "
        "argument, the quality and specificity of the evidence, the use of "
        "course concepts and IPCC findings, the depth across environmental, "
        "social and economic dimensions and equity, and the solutions it "
        "discusses. Take the committee reviews into account. Name concrete "
        "strengths and concrete weaknesses, and say how well the essay meets "
        "each content criterion, as your final answer.",
        [ReadFileTool(case)],
        watch_seat(AgentEventBus(), "content_analyst"),
    )
    clarity_checker = create_agent(
        llm,
        "A university writing tutor. Read the files the subtask names with "
        "read_file: the essay and the rubric. Judge the essay's grammar, "
        "spelling, sentence structure, paragraphing, academic tone and "
        "citations critically, quoting concrete errors, and say how well it "
        "meets the rubric's writing and citation criteria, as your final answer.",
        [ReadFileTool(case)],
        watch_seat(AgentEventBus(), "clarity_style_checker"),
    )
    committee += [
        WorkerAgentTool(
            content_analyst,
            name="content_analyst",
            description=(
                "Delegate content analysis to a professor who reads an essay, "
                "the rubric and the committee reviews of the case folder, and "
                "evaluates argument strength, evidence, and depth. Name the "
                "files in the subtask. The review is filed as "
                f"{REVIEW_FILES['content_analyst']}."
            ),
            side_effect=SideEffect.READ_ONLY,
        ),
        WorkerAgentTool(
            clarity_checker,
            name="clarity_style_checker",
            description=(
                "Delegate a writing-quality review to a writing tutor who reads "
                "an essay and the rubric of the case folder and reports on "
                "grammar, clarity, and style only, ignoring content accuracy. "
                "Name the files in the subtask. The review is filed as "
                f"{REVIEW_FILES['clarity_style_checker']}."
            ),
            side_effect=SideEffect.READ_ONLY,
        ),
        # The rubric aligner's seat is the grading tool itself, rooted at
        # the case folder: the manager names the files, and the tool reads
        # them.
        GradeEssayFromRubricTool(llm, case),
    ]

    # Application prompt content for the manager: fairlib ships only the
    # mandatory JSON format rules, and a local model needs a role and worked
    # examples of the turn shapes to hit the contract reliably. The examples
    # teach delegation, grading, recovering from a review not filed yet,
    # the final answer and a grading tool that keeps failing.
    grade = ("grade_essay_from_rubric", GRADE_INPUT)
    review_content = (
        "content_analyst",
        {"subtask": content_subtask()},
    )
    # The first example delegates the checks that need no other review, and
    # names only seats that are registered: the fact checker exists only
    # when course materials were given.
    first_subtasks = {
        "fact_checker": f"Verify the central factual claims of {ESSAY_FILE}.",
        "clarity_style_checker": (
            f"Review the grammar, clarity and style of {ESSAY_FILE} against "
            f"{RUBRIC_FILE}."
        ),
    }
    first_calls = [
        (tool.name, {"subtask": first_subtasks[tool.name]})
        for tool in committee
        if tool.name in first_subtasks
    ]
    first_thought = (
        "The two checks are independent, so I delegate both in one turn."
        if len(first_calls) > 1
        else "The writing review needs no other review, so I delegate it first."
    )
    builder = PromptBuilder()
    builder.role_definition = RoleDefinition(
        "You are the lead instructor coordinating an essay grading committee. "
        f"The essay is {ESSAY_FILE} in the case folder, beside its rubric "
        f"({RUBRIC_FILE}). Every tool reads the case folder by relative path, "
        "so a subtask names the files to work on and never contains essay "
        "text. Each review is filed into reviews/ when its delegation returns."
    )
    builder.examples.append(
        Example(
            "User: Grade the essay in the case folder.\n"
            + assistant_turn(first_thought, *first_calls)
        )
    )
    builder.examples.append(
        Example(
            "Observation: [content_analyst] <the last review>\n"
            + assistant_turn("Every review is filed, so I grade.", grade)
        )
    )
    builder.examples.append(
        Example(
            "Observation: [grade_essay_from_rubric] Error in tool "
            f"'grade_essay_from_rubric': File '{REVIEW_FILES['content_analyst']}' "
            "does not exist. ...\n"
            + assistant_turn(
                "The content review is not filed yet, so I delegate it.",
                review_content,
            )
        )
    )
    builder.examples.append(
        Example(
            'Observation: [grade_essay_from_rubric] {"graded_criteria": [...], '
            '"overall_feedback": "...", "final_score": 72}\n'
            + assistant_turn(
                "The grade is in, so I finish.",
                ("final_answer", {"text": "Graded: final score 72."}),
            )
        )
    )
    builder.examples.append(
        Example(
            "Observation: [grade_essay_from_rubric] Error in tool "
            "'grade_essay_from_rubric': No grade was produced ...\n"
            + assistant_turn("Grading failed once, so I call it once more.", grade)
            + "\nObservation: [grade_essay_from_rubric] Error in tool "
            "'grade_essay_from_rubric': No grade was produced ...\n"
            + assistant_turn(
                "Grading failed twice, so there is no grade to report.",
                (
                    "final_answer",
                    {"text": "No grade was produced: the grading tool failed twice."},
                ),
            )
        )
    )

    manager_bus = watch_seat(AgentEventBus(), "manager")
    manager_bus.subscribe(ToolBatchScheduledEvent, show_schedule)
    manager_bus.subscribe(ToolCallPostEvent, clerk.file_result)
    return build_worker_manager(
        llm, committee, prompt_builder=builder, events=manager_bus, max_steps=10
    )


def content_subtask() -> str:
    """The content analyst's subtask: the files it reads, the reviews among them."""
    return (
        f"Review the content of {ESSAY_FILE} against {RUBRIC_FILE}, taking "
        f"{REVIEW_FILES['fact_checker']} and {REVIEW_FILES['clarity_style_checker']} "
        "into account."
    )


def manager_task(label: str, fact_checked: bool) -> str:
    """The manager's task: the workflow, which names files and never holds the essay."""
    steps = [
        "Delegate to clarity_style_checker for a review of the writing "
        f"quality of {ESSAY_FILE} against {RUBRIC_FILE}."
    ]
    if fact_checked:
        steps.insert(
            0, f"Delegate to fact_checker to verify the factual claims of {ESSAY_FILE}."
        )
        steps.append(
            "The fact-checking and writing-quality delegations are independent "
            "of each other; issue both in the same turn and they will run "
            "concurrently."
        )
    steps += [
        "After those reviews are filed, delegate to content_analyst with this "
        f"subtask: {content_subtask()}",
        "Once every review is filed, call grade_essay_from_rubric with exactly "
        f"this input: {json.dumps(GRADE_INPUT)}. If it reports that a file does "
        "not exist, delegate the review that files it, then call it again.",
        "STOP CONDITION: once grade_essay_from_rubric returns a grade, do NOT "
        "delegate again; your next turn is the single final_answer action "
        "stating that grade's final_score. If grade_essay_from_rubric fails "
        "for any other reason, call it once more; if it fails again, your "
        "final_answer says that no grade was produced and states no score.",
    ]
    workflow = "".join(f"{i}. {step}\n" for i, step in enumerate(steps, start=1))
    return (
        f"Coordinate your committee to grade the student essay {label} "
        f"on climate change and food security.\n\nWorkflow Steps:\n{workflow}"
    )


async def main(
    essays_dir: str, rubric_path: str, output_dir: str, materials_dir: Optional[str]
) -> None:
    """Grade every essay in essays_dir and write one report each."""
    # The rubric and each essay are read whole, as text. A file that is
    # missing, unreadable, not UTF-8 text or needs an extra that is not
    # installed is a typed error, said here.
    doc_proc = DocumentProcessor()
    try:
        rubric = doc_proc.read_file_text(rubric_path)
        essays = doc_proc.load_whole_documents(essays_dir)
    except (OSError, ImportError, FairlibError) as exc:
        print(f"Could not read the input files: {type(exc).__name__}: {exc}")
        return
    if not rubric:
        print(f"The rubric {rubric_path} holds no text.")
        return
    if not essays:
        print(f"No essays found in {essays_dir}.")
        return

    knowledge_base = setup_knowledge_base(materials_dir) if materials_dir else None

    # One model plays every seat for the whole batch. The grade must tell an
    # excellent submission from an average one, and a 7B grader scores them
    # alike, so the default is a 14B instruct model; override with
    # FAIR_LLM_DEMO_MODEL to experiment.
    llm = HuggingFaceAdapter(
        os.environ.get("FAIR_LLM_DEMO_MODEL", "Qwen/Qwen2.5-14B-Instruct"),
        max_new_tokens=2048,
    )

    # The committee grades anonymous labels and a case folder that holds the
    # essay as essay.txt, so a file name such as student1_excellent cannot
    # reach a reviewer and bias the grade. Each essay is labelled by its
    # position in the batch.
    labels = [f"Essay {i}" for i in range(1, len(essays) + 1)]
    print("\nThe committee sees anonymous labels only:")
    for label, essay in zip(labels, essays):
        print(f"  {label} = {essay.metadata['source']}")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    summary: List[str] = []
    for label, essay in zip(labels, essays):
        filename = Path(essay.metadata["source"]).name
        print(f"\n=== Grading {label} ({filename}) ===")
        with tempfile.TemporaryDirectory(prefix="case_") as tmp:
            case = Path(tmp).resolve()
            write_case_folder(
                case, essay.page_content, rubric, knowledge_base is not None
            )
            clerk = CaseClerk(case, REVIEW_FILES)
            manager = build_committee(llm, case, clerk, knowledge_base)
            try:
                answer = await manager.arun(
                    manager_task(label, knowledge_base is not None)
                )
            except FairlibError as exc:
                answer = f"The manager stopped without an answer: {type(exc).__name__}: {exc}"
            print(f"[manager] final answer:\n{answer}")

        # The grade is the grading tool's typed result, kept by the clerk;
        # the manager's final answer is its own summary of it.
        report = output_path / f"{Path(filename).stem}_grade_report.txt"
        report.write_text(
            format_report(filename, clerk.grade, answer), encoding="utf-8"
        )
        summary.append(f"{label} ({filename}): {score_line(clerk.grade)}")

    print("\n=== Grades ===")
    for line in summary:
        print(f"  {line}")
    print(f"\nGrade reports written to {output_path.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Multi-Agent AI Essay Autograder. With no input files it grades "
            "its built-in sample essays."
        )
    )
    parser.add_argument(
        "--essays",
        type=str,
        default=None,
        help="Directory with student essays. Needs --rubric.",
    )
    parser.add_argument(
        "--rubric",
        type=str,
        default=None,
        help="Path to the grading rubric .txt file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT),
        help="Directory to save grade reports (default: demos/outputs/essay_autograder).",
    )
    parser.add_argument(
        "--course-materials",
        type=str,
        default=None,
        help="Optional: directory with course materials for RAG fact-checking.",
    )
    args = parser.parse_args()

    if args.essays or args.rubric or args.course_materials:
        # Grading your own files: the essays need their rubric; course
        # materials are optional.
        if not args.essays:
            parser.error(
                "--rubric and --course-materials grade your own files: give --essays too"
            )
        if not args.rubric:
            parser.error("--essays needs --rubric")
        if not Path(args.essays).is_dir():
            parser.error(f"--essays {args.essays} is not a directory")
        if not Path(args.rubric).is_file():
            parser.error(f"--rubric {args.rubric} is not a file")
        if args.course_materials and not Path(args.course_materials).is_dir():
            parser.error(
                f"--course-materials {args.course_materials} is not a directory"
            )
        asyncio.run(main(args.essays, args.rubric, args.output, args.course_materials))
    else:
        with tempfile.TemporaryDirectory(prefix="essay_autograder_") as tmp:
            essays_dir, rubric_file, materials_dir = write_samples(Path(tmp))
            print(f"No input files given: using the built-in samples written to {tmp}")
            asyncio.run(
                main(str(essays_dir), str(rubric_file), args.output, str(materials_dir))
            )

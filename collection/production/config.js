// Synthetic demonstration defaults. No benchmark items or participant data are bundled.
// apiBaseUrl="" uses the current origin (localhost in the documented preview).
// Replace the item/assignment URLs with externally supplied study material for collection.
window.STUDY_CONFIG = {
  studyTitle: "Spoken Interpretation Study — Synthetic Demo",
  itemsUrl: "fixtures/synthetic-items.json",
  assignmentsUrl: "fixtures/synthetic-assignments.json",
  itemsPerParticipant: 2,
  maximumRecordingMs: 15000,
  demoCondition: 0,
  apiBaseUrl: "",
  prolificCompletionCode: "REPLACE_WITH_RECRUITMENT_COMPLETION_CODE",
  collectionEnabled: false,
  demoItems: [
  {
    "pair_id": "synthetic_qvs_001",
    "source": "synthetic_demo",
    "ambiguity_type": "question_vs_statement",
    "text": "the orange folder is ready",
    "interpretation_1": "The speaker states that the orange folder is ready.",
    "interpretation_2": "The speaker asks whether the orange folder is ready.",
    "context_before_1": "A teammate asks for an update on the orange folder.",
    "context_after_1": "You can send it to the printer.",
    "context_before_2": "A teammate unexpectedly says that the orange folder can be printed.",
    "context_after_2": "I thought it still needed another page.",
    "linguistic_phenomenon": "Synthetic declarative question versus statement"
  },
  {
    "pair_id": "synthetic_focus_001",
    "source": "synthetic_demo",
    "ambiguity_type": "contrastive_focus",
    "text": "morgan packed the silver kettle",
    "interpretation_1": "The speaker contrasts Morgan with another person who might have packed it.",
    "interpretation_2": "The speaker contrasts the silver kettle with another kettle.",
    "context_before_1": "I heard that Robin packed the silver kettle.",
    "context_after_1": "Robin was elsewhere when the bag was packed.",
    "context_before_2": "I heard that Morgan packed the copper kettle.",
    "context_after_2": "The copper one is still on the shelf.",
    "linguistic_phenomenon": "Synthetic contrastive focus"
  }
]
};

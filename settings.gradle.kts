pluginManagement {
    repositories { google(); mavenCentral(); gradlePluginPortal() }
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories { google(); mavenCentral() }
}
rootProject.name = "VisionAssistant"
include(":app", ":ocr", ":faces")
project(":ocr").projectDir = file("SoloRead/SoloRead/ocr")
project(":faces").projectDir = file("SoloFace (1)/SoloFace/faces")

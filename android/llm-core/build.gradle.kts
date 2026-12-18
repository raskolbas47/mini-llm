// Pure Kotlin/JVM: tokenizer, sampling and the KV-cache generation loop.
// The app supplies onnxruntime-android; tests run the same code on the desktop onnxruntime.
plugins {
    id("org.jetbrains.kotlin.jvm")
}

java {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
}

kotlin {
    compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) }
}

dependencies {
    compileOnly("com.microsoft.onnxruntime:onnxruntime:1.32.0")
    // Desktop onnxruntime >= 1.18 needs msvcp140 >= 14.40, but JDKs load their own older copy
    // and crash on Windows; 1.17.3 runs the same IR 8 / opset 17 model fine.
    testImplementation("com.microsoft.onnxruntime:onnxruntime:1.17.3")
    testImplementation(kotlin("test"))
}

tasks.test {
    useJUnitPlatform()
    systemProperty("assets", rootProject.file("app/src/main/assets").absolutePath)
    testLogging { showStandardStreams = true; events("passed", "failed") }
}

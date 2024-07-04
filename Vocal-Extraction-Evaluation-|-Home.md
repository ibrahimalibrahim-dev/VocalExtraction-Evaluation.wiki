
![image](https://github.com/EngrIbrahimAdnan/VocalExtraction-Evaluation/assets/123921774/438c5ddc-6dd5-478a-8b3a-a029db2b7651)


## Overview
Signal processing is prevalent across different platforms. Its application ranges from scientific fields, such as medicine, to entertainment. The field of vocal extraction is becoming increasingly relevant. This documentation examines four different methods in terms of extraction performance, technicality, and fine-tuning. The four methods are: Librosa, Spleeter, Audacity, and VocalRemover. Upon rigorous evaluation, Spleeter is found to be the most efficient tool for vocal and music extraction.

## I. Introduction
Signal processing’s involvement range across disciplines [1]. Amongst many, these disciplines include medicine, geophysics, and entertainment. Although the phenomenal performance of multimedia systems are taken for granted, such video and high fidelity audio, these developments rely fundamentally on signal processing. 

In particular, the isolation of vocals from music is crucial in various applications [2].  Amongst them is vocalist classification, recovery of lost music information, and lyric detection and adjustment. Due to musical instruments’ nature of repetitiveness in a song, it is assumed that it is in a low-rank subspace. In contrast to that, the nature of vocals in songs varies.

In this paper, four different Methods are used to separate vocals from a music sample. The result of each method are two components: Vocal and Musical.

The first two are python libraries, ‘Librosa’ and ‘Spleeter’. The third is the open-source software, Audacity. The last method is through an online application, ‘VocalRemover’.

Although they are all available to the public, the last tool seems to be restricted by the developer to a certain number of usages per day. Due to this limitation, the song samples are set to three to draw an adequate evaluation across each method. Be that as it may, this restriction, amongst other parameters, is carefully considered during evaluation. 
Therefore, the paper’s assumption is that by evaluating each method with a limited number of mindfully selected samples, a tolerable analysis can be made.

For each method, each step is explained technically for the purpose of it being replicated. Neither library nor software installations are covered in any of those steps. Also, since the paper only tackles functions of interest, tutorials for complete beginners should be referred back to the main official websites.

The scripts for the first two approaches, as well as the project files from the third approach, are provided.
 Python version 3.9 is used on windows 11. As for Audacity, version 3.1.3 is used.

## II. Software and Tools

### A. Librosa
Librosa is a Python library for analyzing audio and music [3]. It equips users with significant tools to achieve creating a successful music retrieval system.

#### Approach
1. **Loading Sample:[4]**
   ```python
   y, sr = librosa.load('Sample.mp3', duration=120)
   ```
2. **Compute Spectrogram’s Magnitude and Phase:**
   ```python
   S_full, phase = librosa.magphase(librosa.stft(y))
   ```
3. **Vocal Separation:**
   ```python
   S_filter = librosa.decompose.nn_filter(S_full, aggregate=np.median, metric='cosine', width=int(librosa.time_to_frames(2, sr=sr)))
   S_filter = np.minimum(S_full, S_filter)
   mask_v = librosa.util.softmask(S_full - S_filter, 10 * S_filter, power=2)
   mask_i = librosa.util.softmask(S_filter, 2 * (S_full - S_filter), power=2)
   S_foreground = mask_v * S_full
   S_background = mask_i * S_full
   Vocal_output = librosa.istft(S_foreground * phase)
   Musical_output = librosa.istft(S_background * phase)
   ```
4. **Save Outputs:**
Since the library has removed output attribute since version 0.8.0 [5], they can be saved using library SoundFile’s write function  instead as illustrated [6]:
   ```python
   import soundfile as sf
   sf.write('Vocal.wav', Vocal_output, sr)
   sf.write('Music.wav', Musical_output, sr)
   ```

### B. Spleeter
This approach uses a Python-written library with pre-trained models that use TensorFlow [7], [8]. It focuses on high separation performance as well as speed performance.

#### Command Line Separation
```shell
spleeter separate -p spleeter:2stems -o Output Sample.mp3
```
where Output is the folder that stores the two extracted components and sample is the song of interest. 2stems corresponds to the stems Vocals and Musical.

It should be noted that only ffmpeg-python should be installed when it comes to ffmpeg packages. Installing both ffmpeg and ffmpeg-python packages would result in the command running into the following error:

$$ERROR: spleeter: ffmpeg binary not found$$

which is documented in online discussions [9].

Since the machine used is windows 11, the command can also be conveniently run inside an environment via the library operating system:

$$os.system(command)$$

where command corresponds to the same one used in the shell.

### C. Audacity
The software is a general audio editor that allows the visualization of audio [10]. In spite of that, as it contains a built-in extraction function, it is investigated as an approach. 

The interface is presented in figure 1. Since the software does not have an automatic plugin to separate the two components, it is done manually by first duplicating the sample of interest, followed by the filtering mechanism. The sample is loaded by a simple drag and drop. 

Under ‘Effect’ from the panel, the built-in function vocal reduction and isolation is found as shown in figure 1. This is the main extraction function used for both sample duplicates to achieve the desired components [11]. 

Although many options are listed, the ones used for vocal and music extraction are Isolate Vocals and Remover Vocals: to mono, respectively.

The parameters vary across sample format. Typically, optimal output is when the low cutoff frequency is small while the high cutoff frequency is larger than 10kHz. Unlike Spleeter, Audacity enforces manual tuning of the extraction tool. However, it does offer a range of other audio functions such as amplification and signal subtraction.

Upon applying the extraction, each component can be listened to with the solo option on the left-hand side of the interface. Clicking on it automatically mutes the other audio and vice versa. 

Each component is saved with the export option under file from the panel. 

![image](https://github.com/EngrIbrahimAdnan/VocalExtraction-Evaluation/assets/123921774/cddd1623-643c-4338-b43c-5ad50cb323f2)

#### Approach
1. **Load Sample:**
   Drag and drop the sample.
2. **Duplicate Sample:**
   Duplicate the sample for separate vocal and music extraction.
3. **Apply Extraction Tool:**
   Use the built-in 'Vocal Reduction and Isolation' function.
4. **Save Components:**
   Export each component using the export option.

### D. VocalRemover
The online application utilizes the support of artificial intelligence to segregate the vocal and instrumental components apart [12]. It is similar to spleeter in terms of simplicity, where the tool does everything upon selection. In addition, a constructed GUI (graphical user interface) makes it very easy to navigate through files.

The main con of this approach is its usage limitation, as it can only be used once every couple of hours.

## III. Results
The sections are split into three. Each section examines one of the three parameters: Extraction performance, technicality, and fine-tuning. They are assessed as such across all samples.

Three songs are examined: "Photograph" by Ed Sheeran, "Yakuza - Baka Mitai (ばかみたい)", and "道" by Chicken Garlic Steak [13]-[15].

### A. Extraction Performance
Librosa shows moderate performance with noticeable component bleed. Audacity performs better in filtering vocals but introduces noise. Spleeter and VocalRemover are more effective, but VocalRemover has usage limitations. Spleeter is superior in extraction performance.

### B. Technicality
Librosa requires multiple functions. Audacity needs parameter adjustments. Spleeter and VocalRemover are straightforward, with Spleeter being the easiest.

### C. Fine-Tuning
Audacity offers extensive modifications. Spleeter allows model training for fine-tuning.

The Table I displays the measurements for the time it takes for each approach to conclude across all samples. The table is obtained from multiple experiments to ensure the recordings are reproducible. It should be noted that some of these tools need to be tested more than once as first recordings tend to be exaggerated at times. Also, the measurements only take into account the processing itself. It neither considers sample load nor file storage.

<p align="center">
  <img src="https://github.com/EngrIbrahimAdnan/VocalExtraction-Evaluation/assets/123921774/e37795f2-5f0b-4239-870d-577cf4ad97bd" />
</p>

## IV. Conclusion
The paper discusses four different approaches to dissecting a song into a vocal and musical component. Those approaches are: Librosa library, Spleeter library, Audacity, and VocalRemover.

Each approach is successfully executed as per the documentation, with the exception of librosa’s write function due to version incompatibility. In spite of the variety of bugs faced, all approaches are rectified, leading to a data compilation. Therefore, despite the process being comprehensive in nature, the objective of assembling the dissected vocal and musical components across all samples under each approach is accomplished. 

To sufficiently rank the approaches, they are assessed in a total of three categories: Extraction performance, technicality, and fine-tuning. As a result of the assessment, Spleeter is found to be the preeminent across all other approaches discussed.

# REFERENCES
1. Oppenheim, A., & Schafer, R. (2010). “Discrete-Time Signal Processing (3rd ed.)”, p.1. Pearson education.
1. Huang, P. et al (2012). “Singing-voice separation from monaural recordings using robust principal component analysis”. IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), 57-60. https://doi.org/10.1109/ICASSP.2012.6287816S
1. McFee, B. et al (2015). “librosa: Audio and music signal analysis in python.” In Proceedings of the 14th python in science conference, 18-25. https://doi.org/10.5281/zenodo.6759664
1. Mcfee, B. (n.d.). “Vocal separation”. Retrieved from: https://librosa.org/librosa_gallery/auto_examples/plot_vocal_separation.html
1. Librosa.org (n.d.). “Changelog”. Retrieved from: https://librosa.org/doc/latest/changelog.html#v0-8-0
1. PySoundFile (n.d.) “API Documentation”. Retrieved from: https://pysoundfile.readthedocs.io/en/0.8.1/#soundfile.write
1. Hennequin, R. et al (June 2020). “Spleeter: a fast and efficient music source separation tool with pre-trained models”. The Journal of Open Source Software (JOSS), 5(50), 2154. https://doi.org/10.21105/joss.02154
1. The Python Package Index (n.d.). “Spleeter 2.3.2”. Retrieved from: https://pypi.org/project/spleeter/
1. Github (Jan 2021). “<class 'spleeter.SpleeterError'>, message: ffmpeg binary not found #546”. Retrieved from: https://github.com/deezer/spleeter/issues/546E
1. Audacity Manual Contents (October 2022). “Credits”. Retrieved from: https://manual.audacityteam.org/man/credits.html
1. Audacity Manual Contents (October 2022). “Vocal Reduction and Isolation”. Retrieved from: https://manual.audacityteam.org/man/vocal_reduction_and_isolation.html
1. vocalremover.org (n.d.). “Vocal Remover and Isolation”. Retrieved from: https://vocalremover.org/
1. Sheeran, E. (2014). Photograph. On X. [Audio file]. Retrieved from: https://play.spotify.com/track/34gCuhDGsG4bRPIf9bb02f?play=true&utm_source=open.spotify.com&utm_medium=open
1. Ryu ga Gotoku Studio by Sega (2017). “Baka Mitai (ばかみたい)”. Retrieved from: https://www.youtube.com/watch?v=g3jCAyPai2Y
1. Chicken Garlic Steak (2013). 道. On Home. [Audio file]. Retrieved from: https://www.cdjapan.co.jp/product/POCE-3074
/**
 * Creates the user-testing questionnaire as a Google Form.
 * How to use: open https://script.google.com -> New project -> paste this file -> Run createForm
 * -> allow access -> open the links printed in the Execution log.
 * The form does not collect e-mail addresses: participants are identified only as P01-P05.
 */
function createForm() {
  const form = FormApp.create('Feedback Aplikasi Live Transcribe')
    .setDescription('Terima kasih sudah mencoba aplikasi transkripsi suara real-time. ' +
                    'Jawaban bersifat anonim dan hanya dipakai untuk tugas mata kuliah Speech Recognition.')
    .setCollectEmail(false)
    .setLimitOneResponsePerUser(false)
    .setProgressBar(false);

  form.addTextItem()
    .setTitle('ID peserta (diisi oleh peneliti)')
    .setHelpText('Contoh: P01')
    .setRequired(true);

  const scale = (title, help) => form.addScaleItem()
    .setTitle(title).setHelpText(help)
    .setBounds(1, 5).setLabels('Sangat buruk', 'Sangat baik')
    .setRequired(true);

  scale('Kemudahan penggunaan', 'Aplikasi mudah dipakai tanpa banyak penjelasan.');
  scale('Kecepatan (responsiveness)', 'Teks muncul cukup cepat saat saya berbicara.');
  scale('Kualitas transkripsi', 'Teks yang muncul sesuai dengan yang diucapkan.');
  scale('Kepuasan keseluruhan', 'Secara keseluruhan saya puas dengan aplikasi ini.');

  form.addMultipleChoiceItem()
    .setTitle('Apakah kamu mau memakai aplikasi ini (di kelas, seminar, rapat, atau Zoom)?')
    .setChoiceValues(['Ya', 'Mungkin', 'Tidak'])
    .setRequired(true);

  form.addParagraphTextItem()
    .setTitle('Saran dan masukan')
    .setHelpText('Apa yang membantu, apa yang mengganggu atau sering salah ditulis, dan fitur apa yang kurang?')
    .setRequired(false);

  Logger.log('Edit form : ' + form.getEditUrl());
  Logger.log('Link isi  : ' + form.getPublishedUrl());
}
